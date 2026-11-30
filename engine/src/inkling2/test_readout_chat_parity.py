"""Compare unchanged chat protocol/token behavior of the same host backend on two serve-loop revisions.

Run with a baseline and patched ink_readout_mock; this is a CPU scheduler regression, not GPU parity.
Only timings and the new readout capability advertisement are excluded from comparison.
"""
import argparse
import os
import subprocess


def stable(line):
    words = line.split()
    if words[0] == "INFO":
        return " ".join(w for w in words if not w.startswith("readout="))
    if words[0] == "PP":
        return " ".join(words[:3])
    if words[0] == "DONE":
        words[3:5] = ["<prefill_ms>", "<decode_ms>"]
    if words[0] == "BDONE":
        words[4] = "<decode_ms>"
        words = ["read=<prefill_ms>" if w.startswith("read=") else w for w in words]
    return " ".join(words)


def run(exe, drafting):
    env = {k: v for k, v in os.environ.items() if not k.startswith("INK_READOUT_")}
    if drafting:
        env["INK_READOUT_DRAFTER"] = "1"
    with subprocess.Popen([exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env=env, text=True) as p:
        transcript = []

        def line():
            value = p.stdout.readline().strip()
            if not value:
                raise AssertionError(f"{exe} exited unexpectedly: {p.poll()}")
            if value.startswith("ERR "):
                raise AssertionError(value)
            transcript.append(stable(value))
            return value

        while not line().startswith("READY "):
            pass
        prompt = ",".join(map(str, range(1, 25)))
        for sampling in ("", " temperature=0.7 top_k=7 top_p=0.9 min_p=0.05 seed=123",
                         " temperature=0.9 seed=987 penalty_repeat=1.4 penalty_freq=0.1 penalty_present=0.2"):
            for mode in ("GEN", "GEN", "BGEN 1", "BGEN 0"):
                p.stdin.write(f"{mode} 10{sampling}" + (" slot_read=1" if mode.startswith("BGEN") else "") + f" {prompt}\n")
                p.stdin.flush()
                while True:
                    value = line()
                    done = value.startswith("BDONE ") if mode.startswith("BGEN") else value.startswith("DONE ")
                    if done:
                        break
        p.stdin.write(f"GEN 0 {prompt}\n")
        p.stdin.flush()
        while not line().startswith("DONE "):
            pass
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.stdin.close()
        p.wait(timeout=10)
        if p.returncode != 0:
            raise AssertionError(f"{exe} exit {p.returncode}")
        return transcript


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("patched")
    args = parser.parse_args()
    for drafting in (False, True):
        before, after = run(args.baseline, drafting), run(args.patched, drafting)
        if before != after:
            for i, (a, b) in enumerate(zip(before, after)):
                if a != b:
                    raise AssertionError(("first differing protocol line", i, a, b))
            raise AssertionError(("protocol lengths differ", len(before), len(after)))
        tokens = [x for x in after if x.startswith(("T ", "BT "))]
        print(f"drafting={'on' if drafting else 'off'}: 13 requests, {len(tokens)} token lines byte-identical; "
              "PP/DONE/BADM/BDONE semantics identical (timings excluded)")


if __name__ == "__main__":
    main()
