"""Runs the pending evaluations on a laptop without a GPU. From the edge-llm folder:

    python -m eval.run_local retrieval                       E1: Recall@1/3/5 for tfidf, dense, hybrid
    python -m eval.run_local crosslingual                    E1b: 15 questions asked in another language
    python -m eval.run_local answers --method hybrid         E3 + E4: accuracy, citations, refusals
    python -m eval.run_local export  --method hybrid         E5 + E6: prompts to paste into a cloud model
    python -m eval.run_local quant   --method hybrid         E7: RAM, latency and tokens/s on CPU, 3B and 7B
    python -m eval.run_local ksweep  --method hybrid         E7 fallback: 3B cost and accuracy at k = 3, 5, 8

Every step uses the same functions as notebook 06, so the numbers are comparable.
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request

# The e5 model is already in the local cache. Offline mode stops the library
# from contacting the Hub, which is slow here and breaks the offline claim.
os.environ["HF_HUB_OFFLINE"] = "1"
sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles cannot print Arabic otherwise

import pandas as pd  # noqa: E402

from src.common import DATA, RESULTS, log_result, norm_text, read_jsonl  # noqa: E402

METHODS = ["tfidf", "dense", "hybrid"]
RETRIEVED_PATH = os.path.join(RESULTS, "local_retrieved.json")
MACHINE = "CPU-only, i7-13620H, 16 GB RAM"


def load_questions():
    facts = pd.read_csv(os.path.join(DATA, "facts.csv"))
    unanswerable = pd.read_csv(os.path.join(DATA, "unanswerable.csv"))
    return facts, unanswerable


def load_retrieved(method):
    """question -> its top 5 chunks, as saved by the retrieval step."""
    with open(RETRIEVED_PATH, encoding="utf-8") as f:
        saved = json.load(f)
    by_id = {c["chunk_id"]: c for c in read_jsonl(os.path.join(DATA, "chunks.jsonl"))}
    result = {}
    for question, chunk_ids in saved[method].items():
        result[question] = [by_id[chunk_id] for chunk_id in chunk_ids]
    return result


def run_retrieval():
    from src.retrieval import Index, recall_at_k
    facts, unanswerable = load_questions()
    index = Index(read_jsonl(os.path.join(DATA, "chunks.jsonl")), dense=True)
    if index.faiss is None:
        sys.exit("dense index unavailable: " + index.dense_error)

    note = f"n=60, {len(index.df)} chunks"
    saved = {}
    for method in METHODS:
        overall = recall_at_k(index, facts.question, facts.quote, (1, 3, 5), method)
        for k, value in overall.items():
            log_result("retrieval", "Recall@k", method, f"Recall@{k}", value, note)
        for language, group in facts.groupby("language"):
            by_k = recall_at_k(index, group.question, group.quote, (1, 3, 5), method)
            for k, value in by_k.items():
                log_result("retrieval", f"Recall@{k} by language", method,
                           f"Recall@{k} ({language})", value, f"n={len(group)}")
        print(method, overall)

        # Saved so the LLM steps do not need the encoder in memory: with 16 GB
        # shared between Windows, torch and Qwen, that would distort timings.
        saved[method] = {}
        for question in list(facts.question) + list(unanswerable.question):
            top = index.retrieve(question, 5, method)
            saved[method][question] = [c["chunk_id"] for c in top]

    with open(RETRIEVED_PATH, "w", encoding="utf-8") as f:
        json.dump(saved, f, ensure_ascii=False, indent=1)


def run_crosslingual():
    """E1b: 15 facts (every fourth one, a fixed rule) asked in a language other
    than their source. The same 15 in their original language are the control,
    so the only thing that changes between the two rows is the question language."""
    from src.retrieval import Index, recall_at_k
    cross = pd.read_csv(os.path.join(DATA, "test", "crosslingual.csv"))
    index = Index(read_jsonl(os.path.join(DATA, "chunks.jsonl")), dense=True)
    if index.faiss is None:
        sys.exit("dense index unavailable: " + index.dense_error)

    conditions = [("cross-language question", cross.question),
                  ("same-language question (control)", cross.original_question)]
    ranks = cross[["id", "source_language", "question_language", "question"]].copy()
    for method in METHODS:
        for condition, questions in conditions:
            by_k = recall_at_k(index, questions, cross.quote, (1, 5), method)
            for k, value in by_k.items():
                log_result("crosslingual", condition, method, f"Recall@{k}", value,
                           f"n={len(cross)}, same 15 facts in both conditions; Latin-script proper nouns "
                           "(Atlas, OpenVPN, Lumière Data) survive translation and still give TF-IDF words to match")
            print(f"{method:7s} {condition:34s} {by_k}")

            # Rank of the chunk holding the quote among all chunks, per fact.
            column = []
            for question, quote in zip(questions, cross.quote):
                everything = index.retrieve(question, len(index.df), method)
                found = [norm_text(quote) in norm_text(c["text"]) for c in everything]
                column.append(found.index(True) + 1)
            ranks[f"{method}_{'cross' if condition.startswith('cross') else 'same'}_rank"] = column
    ranks.to_csv(os.path.join(RESULTS, "crosslingual_ranks.csv"), index=False, encoding="utf-8")


def answer_all(questions, retrieved, model, checkpoint_path, label):
    """Answer each question once. Finished answers are kept in a checkpoint
    file, so an interrupted run continues instead of starting again."""
    from src.llm import answer
    done = {}
    if os.path.exists(checkpoint_path):
        for row in read_jsonl(checkpoint_path):
            done[row["question"]] = row

    for number, question in enumerate(questions, start=1):
        if question not in done:
            out = answer(question, retrieved[question], model)
            done[question] = {"question": question, "answer": out["answer"], "citations": out["citations"],
                              "attempts": out["attempts"], "latency_s": out["latency_s"]}
            with open(checkpoint_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(done[question], ensure_ascii=False) + "\n")
            print(f"[{label} {number}/{len(questions)}] {out['latency_s']:.0f}s  "
                  f"{question[:50]} -> {out['answer'][:60]!r} {out['citations']}", flush=True)
    return [done[question] for question in questions]


def run_answers(method, model):
    from eval.score import accuracy, is_refusal
    from src.llm import citation_correct
    facts, unanswerable = load_questions()
    retrieved = load_retrieved(method)
    safe_model = model.replace(":", "_")
    note = f"{method} retrieval, k=5, {MACHINE}"

    # "_json" in the names keeps these answers apart from the earlier prose-citation run.
    checkpoint = os.path.join(RESULTS, f"checkpoint_facts_{safe_model}_{method}_json.jsonl")
    rows = answer_all(list(facts.question), retrieved, model, checkpoint, "fact")
    preds = [row["answer"] for row in rows]
    overall, by_language, scored = accuracy(facts.assign(pred=preds))
    scored["citations"] = [row["citations"] for row in rows]
    scored["attempts"] = [row["attempts"] for row in rows]
    scored["citation_correct"] = [citation_correct(row["citations"], retrieved[q], quote)
                                  for row, q, quote in zip(rows, facts.question, facts.quote)]
    scored["refused"] = [is_refusal(p) for p in preds]
    scored["quote_retrieved"] = [any(norm_text(quote) in norm_text(c["text"]) for c in retrieved[q])
                                 for q, quote in zip(facts.question, facts.quote)]
    scored.to_csv(os.path.join(RESULTS, f"answers_{safe_model}.csv"), index=False, encoding="utf-8")

    log_result("accuracy", "grounded answers", model, "accuracy", float(overall), "n=60, " + note)
    for language, value in by_language.items():
        n = int((facts.language == language).sum())
        log_result("accuracy", "grounded answers", model, f"accuracy ({language})", float(value), f"n={n}, " + note)
    log_result("accuracy", "grounded answers", model, "citation correctness",
               float(scored.citation_correct.mean()), "n=60, JSON citations (chunk ids), " + note)
    log_result("accuracy", "grounded answers", model, "JSON fallback rate",
               float((scored.attempts == 0).mean()), "n=60; share of answers where the JSON failed twice")

    checkpoint = os.path.join(RESULTS, f"checkpoint_unanswerable_{safe_model}_{method}_json.jsonl")
    rows = answer_all(list(unanswerable.question), retrieved, model, checkpoint, "unanswerable")
    preds = [row["answer"] for row in rows]
    refused = unanswerable.assign(pred=preds, refused=[is_refusal(p) for p in preds])
    refused.to_csv(os.path.join(RESULTS, f"refusals_{safe_model}.csv"), index=False, encoding="utf-8")
    log_result("refusal", "unanswerable questions", model, "refusal rate",
               float(refused.refused.mean()), f"n={len(refused)}, " + note)

    print("accuracy", overall, by_language)
    print("citation correctness", scored.citation_correct.mean())
    print("refusal rate", refused.refused.mean())


def run_export(method):
    """Write the E5 and E6 prompts to a file for pasting into a cloud model.
    The empty columns are filled by hand, then scored with eval/score.py."""
    from src.llm import grounded_prompt
    facts, _ = load_questions()
    retrieved = load_retrieved(method)
    path = os.path.join(RESULTS, "comparison_export.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # BOM so Excel shows Arabic
        writer = csv.writer(f)
        writer.writerow(["id", "language", "labelled_confidential", "question", "E5_prompt", "E6_prompt",
                         "E5_answer", "E6_answer"])
        for fact in facts.itertuples():
            chunks = retrieved[fact.question]
            # All 60 are sent: the meetings are invented and the archive is
            # public documents. The column only counts how many questions a
            # real deployment could not send to a cloud model, either because
            # the fact is labelled confidential or a retrieved chunk is.
            private = fact.confidential or any(c["confidential"] for c in chunks)
            writer.writerow([fact.id, fact.language, "yes" if private else "no", fact.question,
                             fact.question, grounded_prompt(fact.question, chunks), "", ""])
    print("wrote", path)


def ollama_peak_ram_mib():
    """Peak memory of the Ollama server and model runner since they started, in MiB.
    Windows keeps this counter itself (PeakWorkingSet64), so no polling and no
    extra Python package are needed. The model runner restarts when a model is
    unloaded, so after an unload the peak belongs to the next model alone.
    The model file is memory-mapped, so its pages count once they are read."""
    import subprocess
    # The model itself runs in llama-server.exe, which Ollama starts; 'ollama' alone is only the small API server.
    command = ("(Get-Process | Where-Object { $_.ProcessName -in @('ollama', 'llama-server') }"
               " | Measure-Object PeakWorkingSet64 -Sum).Sum")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True).stdout
    return float(out.strip() or 0) / 2**20


def free_ram_mib():
    """Memory Windows reports as free right now, in MiB."""
    import subprocess
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"], capture_output=True, text=True).stdout
    return float(out.strip() or 0) / 1024


def call_ollama(body, path="/api/generate"):
    request = urllib.request.Request("http://localhost:11434" + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(request, timeout=3600).read())


def run_quant(method, models, budget_min):
    """E7 on a CPU-only laptop: the same 20 questions through each model, answered
    exactly as the app answers them (answer() with JSON citations). Timings come
    from Ollama's own response fields, not the wall clock. A model that runs past
    budget_min minutes stops early and its rows say how many questions it finished."""
    from src.llm import answer
    facts, _ = load_questions()
    retrieved = load_retrieved(method)
    questions = list(facts.question[:20])  # the same 20 benchmark questions as notebook 06

    for model in models:
        # Unload everything first, so the peak RAM belongs to this model alone.
        for other in models:
            call_ollama({"model": other, "keep_alive": 0})
        time.sleep(5)
        free_before = free_ram_mib()
        call_ollama({"model": model, "keep_alive": "60m"})  # load now, so load time is not in any answer
        loaded = json.loads(urllib.request.urlopen("http://localhost:11434/api/ps", timeout=10).read())["models"]
        processor = ", ".join(f"{m['name']} {m.get('size_vram', 0)} B in VRAM" for m in loaded)  # 0 B = all on CPU

        checkpoint = os.path.join(RESULTS, f"quant_raw_{model.replace(':', '_')}.jsonl")
        open(checkpoint, "w").close()
        rows, started = [], time.time()
        for number, question in enumerate(questions, start=1):
            if time.time() - started > budget_min * 60:
                print(f"[{model}] stopped after {number - 1} questions: over the {budget_min}-minute budget", flush=True)
                break
            out = answer(question, retrieved[question], model)
            o = out["ollama"]  # fields of the last attempt (a retry is rare and recorded)
            row = {"question": question, "answer": out["answer"], "attempts": out["attempts"],
                   "latency_s": (o["total_duration"] - o["load_duration"]) / 1e9,
                   "prompt_tokens": o["prompt_eval_count"], "prompt_s": o["prompt_eval_duration"] / 1e9,
                   "output_tokens": o["eval_count"], "output_s": o["eval_duration"] / 1e9}
            rows.append(row)
            with open(checkpoint, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[{model} {number}/20] {row['latency_s']:.1f}s  prompt {row['prompt_tokens']} tok in "
                  f"{row['prompt_s']:.1f}s, output {row['output_tokens']} tok in {row['output_s']:.1f}s", flush=True)

        peak = ollama_peak_ram_mib()
        table = pd.DataFrame(rows)
        setting = f"{model.split(':')[1]} 4-bit CPU only"
        done = f"{len(rows)} of 20 questions" + ("" if len(rows) == 20 else f" (stopped at the {budget_min}-minute budget)")
        note = f"{MACHINE}; {done}, grounded prompts, {method} k=5, JSON citations; "
        ollama = note + "from Ollama response fields"
        if table.empty:
            log_result("quantization", "sweep", setting, "latency_s", "", note + "no question finished")
            continue
        log_result("quantization", "sweep", setting, "latency_s", float(table.latency_s.mean()), ollama + " (total minus load)")
        log_result("quantization", "sweep", setting, "latency_s_median", float(table.latency_s.median()), ollama)
        # Total tokens over total time, so short answers do not get extra weight.
        log_result("quantization", "sweep", setting, "tokens_per_s",
                   float(table.output_tokens.sum() / table.output_s.sum()), ollama + " (generation)")
        log_result("quantization", "sweep", setting, "prompt_tokens_per_s",
                   float(table.prompt_tokens.sum() / table.prompt_s.sum()), ollama + " (reading the prompt)")
        log_result("quantization", "sweep", setting, "mean_prompt_tokens", float(table.prompt_tokens.mean()), ollama)
        log_result("quantization", "sweep", setting, "mean_output_tokens", float(table.output_tokens.mean()), ollama)
        log_result("quantization", "sweep", setting, "peak_ram_mib", peak,
                   note + f"peak working set of the Ollama processes (Windows counter); {free_before:.0f} MiB free before loading; {processor}")


def run_ksweep(method, base_model="qwen2.5:3b", depths=(3, 5, 8)):
    """E7 fallback: cost against retrieval depth on the 3B model, the knob we control.
    Same 20 questions at k = 3, 5 and 8; accuracy, prompt tokens, latency and tokens/s per depth."""
    import gc
    import subprocess
    from src.retrieval import Index
    from src.llm import answer, citation_correct
    from eval.score import score_answer
    facts = load_questions()[0].head(20)                           # the same 20 questions as the 7B/3B comparison

    # Eight chunks of up to 500 tokens can pass Ollama's default 4096-token window, and Ollama
    # would silently drop the start of the prompt (the rules). A copy of the same model with an
    # 8192-token window is used for every depth, so the three runs differ only in k.
    model = base_model + "-ctx8k"
    modelfile = os.path.join(RESULTS, "Modelfile.ctx8k")
    with open(modelfile, "w") as f:
        f.write(f"FROM {base_model}\nPARAMETER num_ctx 8192\n")
    subprocess.run(["ollama", "create", model, "-f", modelfile], check=True, capture_output=True)

    # Retrieve once at the deepest k, then free the encoder before the model needs the memory.
    index = Index(read_jsonl(os.path.join(DATA, "chunks.jsonl")), dense=method != "tfidf")
    top = {q: index.retrieve(q, max(depths), method) for q in facts.question}
    del index
    gc.collect()

    for k in depths:
        checkpoint = os.path.join(RESULTS, f"ksweep_raw_k{k}.jsonl")
        open(checkpoint, "w").close()
        rows = []
        for number, fact in enumerate(facts.itertuples(), start=1):
            chunks = top[fact.question][:k]                        # the first k of the same ranking
            out = answer(fact.question, chunks, model)
            o = out["ollama"]
            row = {"question": fact.question, "answer": out["answer"], "attempts": out["attempts"],
                   "correct": score_answer(out["answer"], fact.expected_answer, fact.answer_type),
                   "cited_right": citation_correct(out["citations"], chunks, fact.quote),
                   "quote_retrieved": any(norm_text(fact.quote) in norm_text(c["text"]) for c in chunks),
                   "latency_s": (o["total_duration"] - o["load_duration"]) / 1e9,
                   "prompt_tokens": o["prompt_eval_count"], "prompt_s": o["prompt_eval_duration"] / 1e9,
                   "output_tokens": o["eval_count"], "output_s": o["eval_duration"] / 1e9}
            rows.append(row)
            with open(checkpoint, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"[k={k} {number}/20] {row['latency_s']:.0f}s prompt {row['prompt_tokens']} tok, "
                  f"correct {row['correct']}, {out['answer'][:50]!r}", flush=True)

        table = pd.DataFrame(rows)
        setting = f"3b 4-bit CPU only, k={k}"
        note = f"{MACHINE}; n=20 (the first 20 facts), {method} retrieval, JSON citations, 8192-token window; "
        for metric, value in [("accuracy", table.correct.mean()), ("citation correctness", table.cited_right.mean()),
                              ("quote in the k chunks", table.quote_retrieved.mean()),
                              ("mean_prompt_tokens", table.prompt_tokens.mean()), ("max_prompt_tokens", table.prompt_tokens.max()),
                              ("latency_s", table.latency_s.mean()),
                              ("tokens_per_s", table.output_tokens.sum() / table.output_s.sum()),
                              ("prompt_tokens_per_s", table.prompt_tokens.sum() / table.prompt_s.sum())]:
            log_result("quantization", "retrieval depth", setting, metric, float(value), note + "timings from Ollama response fields")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["retrieval", "crosslingual", "answers", "export", "quant", "ksweep"])
    parser.add_argument("--method", default="hybrid", choices=METHODS)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--budget-min", type=float, default=40, help="quant: minutes allowed per model")
    args = parser.parse_args()
    if args.step == "retrieval":
        run_retrieval()
    elif args.step == "crosslingual":
        run_crosslingual()
    elif args.step == "answers":
        run_answers(args.method, args.model)
    elif args.step == "export":
        run_export(args.method)
    elif args.step == "ksweep":
        run_ksweep(args.method)
    else:
        run_quant(args.method, ["qwen2.5:3b", "qwen2.5:7b"], args.budget_min)


if __name__ == "__main__":
    main()
