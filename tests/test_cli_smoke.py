#!/usr/bin/env python3
"""Actual CLI smoke test against tiny deterministic synthetic checkpoints."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile
from toy_fixture import create


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def run(exe, *args):
    return subprocess.run([str(exe), *map(str, args)], capture_output=True,
                          timeout=15, check=False)


def main(exe):
    exe = Path(exe).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="mini-llama-cli-") as td:
        temp=Path(td)
        model, tok = create(temp/"tied")
        umodel, utok = create(temp/"untied", untied=True)

        def common(m, t):
            return ["--model", m, "--tokenizer", t, "--prompt", "A",
                    "--no-bos", "--no-eos", "--max-tokens", "3"]

        for m,t,wanted in ((model,tok,b"AAA"),(umodel,utok,b"BBB")):
            p=run(exe,*common(m,t))
            require(p.returncode==0,(p.returncode,p.stdout,p.stderr))
            require(p.stdout==wanted,("only generated continuation on stdout",p.stdout,wanted))
            require(re.search(rb"generated_tokens\s*[:=]\s*3\b",p.stderr),
                    ("actual generated-token count missing",p.stderr))
            require(b"prefill_tokens" in p.stderr and b"stop_reason" in p.stderr,
                    ("actual diagnostics expected on stderr",p.stderr))

        # Regression for the original current/next-token off-by-one: exactly
        # one requested token emits that sampled token, not the prefilling prompt.
        single = ["--model", model, "--tokenizer", tok, "--prompt", "B", "--no-bos"]
        p=run(exe,*single,"--no-eos","--max-tokens","1")
        require(p.returncode==0 and p.stdout==b"A" and
                re.search(rb"generated_tokens\s*[:=]\s*1\b",p.stderr),
                ("exact one generated token",p.returncode,p.stdout,p.stderr))

        # The candidate token ID for A is 68. Stop on it before emission and
        # never count an unprinted EOS as generated text.
        p=run(exe,*single,"--eos-id","68","--max-tokens","3")
        require(p.returncode==0 and p.stdout==b"" and
                b"generated_tokens=0" in p.stderr and b"stop_reason=eos" in p.stderr,
                ("EOS is neither emitted nor counted",p.returncode,p.stdout,p.stderr))
        p=run(exe,*single,"--no-eos","--max-tokens","0")
        require(p.returncode==0 and p.stdout==b"" and
                b"generated_tokens=0" in p.stderr and b"stop_reason=max_tokens" in p.stderr,
                ("zero requested tokens",p.returncode,p.stdout,p.stderr))

        # Binary output must preserve raw byte fallback exactly on all OSes.
        # In particular, the Windows C runtime must not translate LF to CRLF.
        for wanted in (b"\n", b"\x00"):
            raw_model, raw_tok = create(temp / f"raw-{wanted[0]:02x}", untied=True,
                                        untied_winner=wanted[0])
            p = run(exe, "--model", raw_model, "--tokenizer", raw_tok, "--prompt", "A",
                    "--no-bos", "--no-eos", "--max-tokens", "1")
            require(p.returncode == 0 and p.stdout == wanted and
                    re.search(rb"generated_tokens\s*[:=]\s*1\b", p.stderr),
                    ("raw byte output must be exact", wanted, p.returncode, p.stdout, p.stderr))

        def sample(temperature="0.8"):
            p=run(exe,*common(model,tok),"--temperature",temperature,"--seed","1947")
            require(p.returncode==0,(p.returncode,p.stdout,p.stderr))
            return p.stdout
        require(sample()==sample()==sample("8e-1"),
                "same seed and equivalent temperature syntax must reproduce output bytes")
        for invalid_temp in ("NaN", "Inf", "-0.1", "0.8junk", " 0.8", "0.8 "):
            p = run(exe, *common(model, tok), "--temperature", invalid_temp)
            require(p.returncode == 2 and not p.stdout,
                    ("invalid temperature accepted", invalid_temp, p.returncode, p.stdout, p.stderr))

        bad=temp/"invalid.bin"
        bad.write_bytes(model.read_bytes()[:-1])
        for missing in (temp/"does-not-exist.bin",bad):
            p=run(exe,*common(missing,tok))
            require(p.returncode!=0 and not p.stdout,
                    ("missing/truncated model fail closed",p.returncode,p.stdout,p.stderr))
        malformed_tok=temp/"bad-tokenizer.bin"
        malformed_tok.write_bytes(tok.read_bytes()[:-1])
        p=run(exe,*common(model,malformed_tok))
        require(p.returncode!=0 and not p.stdout,("truncated tokenizer accepted",p))

        p=run(exe,"--model",model,"--tokenizer",tok,"--prompt","A"*64,
              "--no-bos","--no-eos","--max-tokens","3")
        require(p.returncode!=0 and not p.stdout,("prompt beyond context must fail",p))

        p=run(exe,"--max-tokens","-1")
        require(p.returncode==2 and not p.stdout,("bad argument usage",p))
        help_result=run(exe,"--help")
        require(help_result.returncode==0 and b"--model" in help_result.stdout,("help",help_result))
        ver=run(exe,"--version")
        require(ver.returncode==0 and bool(ver.stdout.strip()),("version",ver))
    print("CLI toy tied/untied, exact raw bytes, deterministic sampling, invalid files/arguments and context PASS")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exe",required=True)
    a=p.parse_args()
    main(a.exe)
