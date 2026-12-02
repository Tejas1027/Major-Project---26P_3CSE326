"""Train a baseline DKT model from EdNet-KT3 with KT2 fallback.

Expected input layout:
  data/ednet/KT3/*.csv       richer action log per student (preferred)
  data/ednet/KT2/*.csv       fallback logs for students missing from KT3
  data/ednet/content/questions.csv (or question.csv) with question_id/correct_answer

Start small on Windows:
  python train_ednet_kt2.py --data-dir data/ednet --max-students 3000 --epochs 3
"""

import argparse
from array import array
import csv
from contextlib import ExitStack
from dataclasses import dataclass
import io
import json
import os
import random
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from ednet_model import DeepKnowledgeTracing


EVENT_DTYPE = np.dtype([("token", "<i4"), ("question", "<i4"), ("correct", "i1")])


@dataclass(frozen=True)
class StudentLog:
    student_id: str
    dataset: str
    path: Path | None = None
    archive_member: str | None = None


def read_answer_key(data_dir):
    """Read the question key from an extracted folder or the original ZIP."""
    content_dir = data_dir / "content"
    for name in ("questions.csv", "question.csv"):
        path = content_dir / name
        if path.exists():
            with path.open(newline="", encoding="utf-8-sig") as handle:
                return _parse_answer_key(handle, path)

    archive_path = data_dir / "ednet-content.zip"
    if archive_path.exists():
        with ZipFile(archive_path) as archive:
            for member in ("contents/questions.csv", "contents/question.csv"):
                if member in archive.namelist():
                    with archive.open(member) as raw:
                        with io.TextIOWrapper(raw, encoding="utf-8-sig", newline="") as handle:
                            return _parse_answer_key(handle, archive_path)
    raise FileNotFoundError(f"Could not find questions.csv under {content_dir} or in {data_dir / 'ednet-content.zip'}")


def _parse_answer_key(handle, source):
    reader = csv.DictReader(handle)
    if not reader.fieldnames or not {"question_id", "correct_answer"}.issubset(reader.fieldnames):
        raise ValueError(f"Question content CSV at {source} must contain question_id and correct_answer columns")
    answer_key = {}
    for row in reader:
        question_id = (row.get("question_id") or "").strip()
        correct_answer = (row.get("correct_answer") or "").strip().lower()
        if question_id and correct_answer:
            answer_key.setdefault(question_id, correct_answer)
    if not answer_key:
        raise ValueError(f"Question content CSV at {source} contains no valid answer keys")
    return answer_key


def student_events(student, answer_key, question_to_index, action_to_index, archives, quality):
    """Encode KT2/KT3 actions plus final question outcomes as model inputs."""
    events, pending = [], {}
    question_count = len(question_to_index)

    def action_token(action_type, item_id, source):
        key = f"{action_type}:{item_id[:1]}:{source}"
        action_to_index.setdefault(key, question_count * 2 + len(action_to_index))
        return action_to_index[key]

    if student.path is not None:
        handle_context = student.path.open(newline="", encoding="utf-8-sig")
    else:
        handle_context = io.TextIOWrapper(
            archives[student.dataset].open(student.archive_member),
            encoding="utf-8-sig",
            newline="",
        )
    with handle_context as handle:
        reader = csv.DictReader(handle)
        needed = {"action_type", "item_id", "user_answer"}
        if not reader.fieldnames or not needed.issubset(reader.fieldnames):
            quality["invalid_student_files"] += 1
            return events
        seen_rows = set()
        for row in reader:
            quality["rows_seen"] += 1
            signature = tuple((field, row.get(field) or "") for field in reader.fieldnames)
            if signature in seen_rows:
                quality["duplicate_rows_removed"] += 1
                continue
            seen_rows.add(signature)
            action = row["action_type"].strip()
            item_id = row["item_id"].strip()
            source = (row.get("source") or "").strip()
            if action in {"enter", "quit"}:
                events.append((action_token(action, item_id, source), None, None))
                if action == "enter" and item_id.startswith("b"):
                    pending = {}
            elif action == "respond" and item_id.startswith("q"):
                # Repeated responds are edits; only the last response is final.
                if item_id in pending:
                    quality["superseded_responses"] += 1
                pending[item_id] = row.get("user_answer", "").strip().lower()
            elif action == "submit":
                events.append((action_token(action, item_id, source), None, None))
                for question_id, answer in pending.items():
                    if question_id in answer_key and question_id in question_to_index and answer:
                        question_index = question_to_index[question_id]
                        correct = int(answer == answer_key[question_id])
                        token = question_index + (question_count if correct else 0)
                        events.append((token, question_index, correct))
                        quality["question_outcomes"] += 1
                    elif question_id not in answer_key or question_id not in question_to_index:
                        quality["unknown_question_responses"] += 1
                pending = {}
    return events


def chunk_events(events, chunk_len):
    # Each input predicts the next event, so a segment needs one extra event.
    for start in range(0, len(events) - 1, chunk_len):
        segment = events[start:start + chunk_len + 1]
        if len(segment) > 1 and any(event[1] is not None for event in segment[1:]):
            yield segment


def select_student_files(data_dir):
    """Use one log per student: KT3 when present, otherwise KT2.

    KT3 contains the KT2 question-response behavior plus explanation/lecture
    interactions, so using both files for the same student would double count
    highly overlapping histories and leak learners across train/validation.
    """
    selected = {}
    sources = {}
    duplicate_student_logs_prevented = 0
    for dataset_name in ("KT2", "KT3"):
        dataset_dir = data_dir / dataset_name
        if dataset_dir.is_dir():
            for path in dataset_dir.glob("*.csv"):
                if path.stem in selected:
                    duplicate_student_logs_prevented += 1
                selected[path.stem] = StudentLog(path.stem, dataset_name, path=path)
                sources[path.stem] = dataset_name
            continue
        archive_path = data_dir / f"ednet-{dataset_name.lower()}.zip"
        if archive_path.exists():
            with ZipFile(archive_path) as archive:
                for member in archive.namelist():
                    if member.startswith(f"{dataset_name}/") and member.lower().endswith(".csv"):
                        student_id = Path(member).stem
                        if student_id in selected:
                            duplicate_student_logs_prevented += 1
                        selected[student_id] = StudentLog(student_id, dataset_name, archive_member=member)
                        sources[student_id] = dataset_name
    files = sorted(selected.values(), key=lambda student: student.student_id)
    if not files:
        raise FileNotFoundError(f"No student CSV files or EdNet ZIP archives found under {data_dir}")
    return files, sources, duplicate_student_logs_prevented


def batch_loss(model, batch, question_count, device):
    xs = [torch.tensor([token for token, _, _ in seq[:-1]]) for seq in batch]
    target_qs = [torch.tensor([event[1] if event[1] is not None else 0 for event in seq[1:]]) for seq in batch]
    target_y = [torch.tensor([float(event[2] or 0) for event in seq[1:]], dtype=torch.float32) for seq in batch]
    x = pad_sequence(xs, batch_first=True, padding_value=0).to(device)
    q = pad_sequence(target_qs, batch_first=True, padding_value=0).to(device)
    y = pad_sequence(target_y, batch_first=True, padding_value=0).to(device)
    target_mask = [torch.tensor([event[1] is not None for event in seq[1:]], dtype=torch.bool) for seq in batch]
    mask = pad_sequence(target_mask, batch_first=True, padding_value=False).to(device)
    logits = model(x, q)
    return nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask]), int(mask.sum().item())


def event_array(events):
    packed = np.empty(len(events), dtype=EVENT_DTYPE)
    packed["token"] = [event[0] for event in events]
    packed["question"] = [event[1] if event[1] is not None else -1 for event in events]
    packed["correct"] = [event[2] if event[2] is not None else -1 for event in events]
    return packed


def chunk_references(sequences, sequence_indices, chunk_len, packed_events):
    """Store only compact offsets for chunks; event data stays memory-mapped."""
    refs = array("Q")
    question_events = packed_events["question"]
    for sequence_index in sequence_indices:
        sequence_start, sequence_length, _split, _source = sequences[sequence_index]
        for local_start in range(0, sequence_length - 1, chunk_len):
            local_end = min(sequence_length, local_start + chunk_len + 1)
            target_start = sequence_start + local_start + 1
            target_end = sequence_start + local_end
            if np.any(question_events[target_start:target_end] >= 0):
                refs.extend((sequence_start + local_start, target_end))
    if not refs:
        return np.empty((0, 2), dtype=np.uint64)
    return np.frombuffer(refs, dtype=np.uint64).reshape(-1, 2)


def batch_from_references(references, packed_events):
    batch = []
    for start, end in references:
        entries = packed_events[int(start):int(end)]
        batch.append([
            (
                int(event["token"]),
                None if int(event["question"]) < 0 else int(event["question"]),
                None if int(event["correct"]) < 0 else int(event["correct"]),
            )
            for event in entries
        ])
    return batch


def evaluate(model, chunk_refs, packed_events, question_count, device, batch_size):
    model.eval()
    weighted_loss = 0.0
    target_count = 0
    with torch.inference_mode():
        for start in range(0, len(chunk_refs), batch_size):
            refs = chunk_refs[start:start + batch_size]
            loss, batch_targets = batch_loss(
                model,
                batch_from_references(refs, packed_events),
                question_count,
                device,
            )
            weighted_loss += loss.item() * batch_targets
            target_count += batch_targets
    if not target_count:
        raise ValueError("The evaluation split has no answer outcomes to score.")
    return weighted_loss / target_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/ednet"))
    parser.add_argument("--max-students", type=int, default=5000)
    parser.add_argument("--max-events", type=int, default=2000000)
    parser.add_argument("--chunk-len", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-threads", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("models/ednet_kt2"))
    args = parser.parse_args()

    if args.max_students < 0 or args.max_events < 0:
        parser.error("--max-students and --max-events must be zero (unlimited) or positive.")
    if args.epochs < 1 or args.batch_size < 1 or args.chunk_len < 2 or args.num_threads < 1:
        parser.error("epochs, batch size, chunk length, and thread count must be positive.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    answer_key = read_answer_key(args.data_dir)
    questions = sorted(answer_key)
    question_to_index = {question_id: i for i, question_id in enumerate(questions)}

    files, file_sources, duplicate_student_logs_prevented = select_student_files(args.data_dir)
    random.shuffle(files)
    selected_files = files[:args.max_students] if args.max_students > 0 else files
    train_end = max(1, int(len(selected_files) * 0.8))
    validation_end = max(train_end + 1, int(len(selected_files) * 0.9))
    student_splits = {
        student.student_id: ("train" if index < train_end else "validation" if index < validation_end else "test")
        for index, student in enumerate(selected_files)
    }
    split_indices = {"train": [], "validation": [], "test": []}
    students_by_dataset = {"KT2": 0, "KT3": 0}
    action_to_index = {}
    quality = {
        "rows_seen": 0,
        "duplicate_rows_removed": 0,
        "superseded_responses": 0,
        "question_outcomes": 0,
        "unknown_question_responses": 0,
        "invalid_student_files": 0,
    }
    sequences = []
    total_events = 0
    archive_names = {student.dataset for student in selected_files if student.path is None}
    with tempfile.TemporaryDirectory(prefix="ednet-training-cache-") as cache_dir:
        event_cache_path = Path(cache_dir) / "events.bin"
        with event_cache_path.open("wb") as cache_handle, ExitStack() as stack:
            archives = {
                name: stack.enter_context(ZipFile(args.data_dir / f"ednet-{name.lower()}.zip"))
                for name in archive_names
            }
            for file_number, student in enumerate(selected_files, start=1):
                events = student_events(student, answer_key, question_to_index, action_to_index, archives, quality)
                if len(events) >= 2 and any(event[1] is not None for event in events[1:]):
                    packed = event_array(events)
                    packed.tofile(cache_handle)
                    split = student_splits[student.student_id]
                    split_indices[split].append(len(sequences))
                    sequences.append((total_events, len(events), split, file_sources[student.student_id]))
                    total_events += len(events)
                    students_by_dataset[file_sources[student.student_id]] += 1
                if args.max_events > 0 and total_events >= args.max_events:
                    break
                if file_number % 5000 == 0:
                    print(
                        f"Prepared {file_number}/{len(selected_files)} learners; {total_events:,} events, "
                        f"{quality['duplicate_rows_removed']:,} exact duplicate rows removed.",
                        flush=True,
                    )
            cache_handle.flush()

        if len(sequences) < 30 or not split_indices["validation"] or not split_indices["test"]:
            raise ValueError("Not enough valid learners for separate train, validation, and test splits.")

        packed_events = np.memmap(event_cache_path, dtype=EVENT_DTYPE, mode="r", shape=(total_events,))
        train_chunks = chunk_references(sequences, split_indices["train"], args.chunk_len, packed_events)
        validation_chunks = chunk_references(sequences, split_indices["validation"], args.chunk_len, packed_events)
        test_chunks = chunk_references(sequences, split_indices["test"], args.chunk_len, packed_events)
        if not len(train_chunks) or not len(validation_chunks) or not len(test_chunks):
            raise ValueError("One of the student splits has no usable quiz-answer sequences.")

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        question_count = len(questions)
        input_vocab_size = question_count * 2 + len(action_to_index)
        model = DeepKnowledgeTracing(question_count, input_vocab_size=input_vocab_size).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        best_val_loss = float("inf")
        best_state = None
        best_epoch = 0
        for epoch in range(args.epochs):
            np.random.shuffle(train_chunks)
            model.train()
            batch_losses = []
            batch_count = int(np.ceil(len(train_chunks) / args.batch_size))
            for batch_index, start in enumerate(range(0, len(train_chunks), args.batch_size), start=1):
                refs = train_chunks[start:start + args.batch_size]
                loss, _target_count = batch_loss(
                    model,
                    batch_from_references(refs, packed_events),
                    question_count,
                    device,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                batch_losses.append(loss.item())
                if batch_index % 500 == 0 or batch_index == batch_count:
                    print(f"Epoch {epoch + 1}/{args.epochs}: trained batch {batch_index:,}/{batch_count:,}", flush=True)

            epoch_val_loss = evaluate(model, validation_chunks, packed_events, question_count, device, args.batch_size)
            print(
                f"Epoch {epoch + 1}/{args.epochs}: train_loss={np.mean(batch_losses):.4f}, "
                f"validation_loss={epoch_val_loss:.4f}",
                flush=True,
            )
            if epoch_val_loss < best_val_loss:
                best_val_loss = epoch_val_loss
                best_epoch = epoch + 1
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

        if best_state is None:
            raise RuntimeError("Training did not produce a valid checkpoint.")
        model.load_state_dict(best_state)
        test_loss = evaluate(model, test_chunks, packed_events, question_count, device, args.batch_size)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.cpu().state_dict(), args.output_dir / "model.pt")
        metadata = {
            "questions": questions,
            "action_to_index": action_to_index,
            "input_vocab_size": input_vocab_size,
            "model": "DKT-GRU",
            "dataset": "EdNet-KT3 preferred, EdNet-KT2 fallback",
            "datasets_used": [name for name, count in students_by_dataset.items() if count],
            "students_by_dataset": students_by_dataset,
            "activity_action_types": sorted({key.split(":", 1)[0] for key in action_to_index}),
            "seed": args.seed,
            "split_policy": "student-level 80/10/10 train/validation/test",
            "students_used": len(sequences),
            "train_students": len(split_indices["train"]),
            "validation_students": len(split_indices["validation"]),
            "test_students": len(split_indices["test"]),
            "events_used": total_events,
            "train_chunks": int(len(train_chunks)),
            "validation_chunks": int(len(validation_chunks)),
            "test_chunks": int(len(test_chunks)),
            "data_quality": quality,
            "duplicate_row_policy": "exact duplicate source rows removed within each student log",
            "duplicate_student_logs_prevented": duplicate_student_logs_prevented,
            "epochs_requested": args.epochs,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "test_loss": test_loss,
            "device": str(device),
            "num_threads": args.num_threads,
            "chunk_len": args.chunk_len,
            "batch_size": args.batch_size,
        }
        (args.output_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
        print(f"Final test_loss={test_loss:.4f}")
        print(f"Saved checkpoint to {args.output_dir.resolve()}")
        packed_events._mmap.close()


if __name__ == "__main__":
    main()
