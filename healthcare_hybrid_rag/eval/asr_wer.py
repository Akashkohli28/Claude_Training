"""ASR WER + retrieval impact. Clips: eval/audio/<name>.wav with reference <name>.txt and optional <name>.json
({"kind":"medical"|"general","doc_id":..., "snippet":...}). If no clips exist, tries to synthesize them with piper (offline TTS)."""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hybrid_rag.asr import transcribe
from hybrid_rag.config import load_config
from hybrid_rag.metrics import wer, recall_at_k
from hybrid_rag.pipeline import RagPipeline

AUDIO = ROOT / "eval" / "audio"
CLIPS = [  # (name, kind, text, doc_id, snippet)
    ("c01", "medical", "What is the starting dose of metformin 500 milligrams", "med-metformin", "500mg"),
    ("c02", "medical", "Is lisinopril safe with sacubitril", "med-lisinopril", "sacubitril"),
    ("c03", "medical", "What does C P T nine nine two one three cost", "billing-policy", "99213"),
    ("c04", "medical", "Does my plan cover type two diabetes services", "benefits-guide", "e11.9"),
    ("c05", "medical", "What are the signs of lactic acidosis", "med-metformin", "lactic acidosis"),
    ("c06", "general", "How do I reset my patient portal password", "faq-general", "forgot password"),
    ("c07", "general", "What is the late cancellation fee for appointments", "appointment-rules", "$35"),
    ("c08", "general", "When is the clinic open on Saturday", "faq-general", "saturday"),
    ("c09", "general", "How can I request my medical records", "faq-general", "records"),
    ("c10", "general", "Can I book a telehealth visit", "appointment-rules", "telehealth"),
]


def synth():
    from piper import PiperVoice  # optional dependency
    import wave, glob
    model = next(iter(glob.glob(str(AUDIO / "*.onnx"))), None)
    if not model: raise RuntimeError("no piper .onnx voice in eval/audio")
    v = PiperVoice.load(model)
    for n, k, t, d, s in CLIPS:
        with wave.open(str(AUDIO / f"{n}.wav"), "wb") as w: v.synthesize_wav(t, w)
        (AUDIO / f"{n}.txt").write_text(t); (AUDIO / f"{n}.json").write_text(json.dumps({"kind": k, "doc_id": d, "snippet": s}))


def main():
    AUDIO.mkdir(exist_ok=True)
    if not list(AUDIO.glob("*.wav")):
        try: synth()
        except Exception as e:
            print(f"No clips in eval/audio and TTS unavailable ({e}).\nRecord clips (wav) of the sentences in CLIPS, save the exact reference as <name>.txt "
                  "(+ optional <name>.json with kind/doc_id/snippet), then re-run."); sys.exit(2)
    cfg = load_config(); pl = RagPipeline(cfg); pl._ensure(cfg)
    rows = []
    for wav in sorted(AUDIO.glob("*.wav")):
        ref = wav.with_suffix(".txt").read_text().strip()
        meta = json.loads(wav.with_suffix(".json").read_text()) if wav.with_suffix(".json").exists() else {"kind": "general"}
        t0 = time.perf_counter(); hyp = transcribe(str(wav), cfg); dt = time.perf_counter() - t0
        row = {"clip": wav.stem, "kind": meta["kind"], "ref": ref, "hyp": hyp, "wer": wer(ref, hyp), "asr_s": round(dt, 2)}
        if "doc_id" in meta:
            def hit(q):
                ids = pl.retrieve(q)["candidates"]
                return recall_at_k([pl._meta[i]["meta"]["doc_id"] == meta["doc_id"] and meta["snippet"].lower() in pl._meta[i]["text"].lower() for i in ids], 5)
            row["r5_clean"], row["r5_asr"] = hit(ref), hit(hyp)
        rows.append(row); print(json.dumps(row))
    avg = lambda v: sum(v) / len(v) if v else None
    res = {"clips": len(rows), "wer_general": avg([r["wer"] for r in rows if r["kind"] == "general"]),
           "wer_medical": avg([r["wer"] for r in rows if r["kind"] == "medical"]),
           "recall5_clean": avg([r["r5_clean"] for r in rows if "r5_clean" in r]), "recall5_asr": avg([r["r5_asr"] for r in rows if "r5_asr" in r]), "rows": rows}
    (ROOT / "eval" / "results").mkdir(exist_ok=True); (ROOT / "eval" / "results" / "wer.json").write_text(json.dumps(res, indent=1))
    print({k: v for k, v in res.items() if k != "rows"})


if __name__ == "__main__":
    main()
