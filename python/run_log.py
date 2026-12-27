import datetime
import os
import runpy
import sys
import traceback


# write to the screen and the file at once
class Tee:
    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, s):
        try:
            self.stream.write(s)
        except UnicodeEncodeError:
            self.stream.write(s.encode("ascii", "replace").decode("ascii"))
        self.f.write(s)
        if "\n" in s:
            self.flush()
        return len(s)

    def flush(self):
        self.stream.flush()
        self.f.flush()

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self.stream, name)


def main():
    args = sys.argv[1:]
    log_dir = "logs"
    if args[:1] == ["--log-dir"]:
        log_dir, args = args[1], args[2:]
    if not args:
        raise SystemExit("Usage: python run_log.py [--log-dir folder] script.py [arguments]")
    script = args[0]
    if not os.path.exists(script):
        raise SystemExit(f"Script not found: {script}")

    os.makedirs(log_dir, exist_ok=True)
    now = datetime.datetime.now()
    stem = os.path.splitext(os.path.basename(script))[0]
    path = os.path.join(log_dir, f"{stem}_{now:%Y%m%d_%H%M%S}.log")

    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# command: python {' '.join(args)}\n# started: {now:%Y-%m-%d %H:%M:%S}\n\n")
        out, err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(out, f), Tee(err, f)
        sys.argv = args
        sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
        code = 0
        try:
            runpy.run_path(script, run_name="__main__")
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
            if e.code not in (None, 0) and not isinstance(e.code, int):
                print(e.code, file=sys.stderr)
        except BaseException:
            traceback.print_exc()
            code = 1
        finally:
            end = datetime.datetime.now()
            sys.stdout.flush()
            f.write(f"\n# finished: {end:%Y-%m-%d %H:%M:%S} ({(end - now).total_seconds():.0f}s), exit code {code}\n")
            sys.stdout, sys.stderr = out, err
    print(f"\nLog saved: {path}")
    sys.exit(code)


if __name__ == "__main__":
    main()
