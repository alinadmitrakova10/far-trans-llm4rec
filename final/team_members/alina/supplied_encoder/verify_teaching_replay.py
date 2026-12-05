"""Repeat the teaching equivalence check using the actual cached FP16 replies."""

from argparse import ArgumentParser, Namespace
import json
import os
from pathlib import Path

import run_supplied as runner


REAL_REPLAY = """
import json, os, sys
from pathlib import Path

sys.path.insert(0, sys.argv.pop(1))
import encoder

answers = json.loads(Path(os.environ["TEAM5_TEACHING_REPLIES"]).read_bytes())

class RecordedReplies:
    metadata = {"fixture": "recorded Qwen3-1.7B FP16 replies"}

    def __init__(self, *args):
        pass

    def generate(self, prompt, max_new_tokens):
        assert max_new_tokens == 160
        return answers[prompt]

encoder.LocalGenerator = RecordedReplies
encoder.main()
"""


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    answers = {}
    for window in ("val", "dev"):
        native = run / "native" / window
        if not (native / "completed.json").is_file():
            raise ValueError(f"Run {window} before replaying the teaching comparison")
        with (native / "generations.jsonl").open(encoding="utf-8") as log:
            for line in log:
                record = json.loads(line)
                settings = record["settings"]
                if (settings["model"], settings["requested_revision"], settings["dtype"],
                    record["max_new_tokens"]) != (runner.MODEL, runner.REVISION, "torch.float16", 160):
                    raise ValueError("Generation log contains an unexpected model configuration")
                response = record["response"]
                if answers.setdefault(record["prompt"], response) != response:
                    raise ValueError("The two windows contain different replies for one prompt")
    replay_dir = run / "teaching_fp16_replay"
    replay_dir.mkdir(exist_ok=True)
    answers_file = replay_dir / "replies.json"
    runner.write_json(answers_file, answers)
    os.environ["TEAM5_TEACHING_REPLIES"] = str(answers_file)
    runner.TEACHING_REPLAY = REAL_REPLAY
    result = runner.validate_teaching(
        Namespace(out=replay_dir, data=args.data.resolve()),
        run / "source/pristine", run / "source/adapted", require_fallback=False,
    )
    result["reply_source"] = "Recorded native Qwen3-1.7B FP16 generations from frozen VAL and DEV"
    result["reran_model_for_teaching"] = False
    runner.write_json(run / "teaching_fp16_replay.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
