"""Autograder checks for the innlating assignments.

Published in each assignment's Classroom 50 bundle and run from the
student's checkout as:

    python3 "$CLASSROOM50_BUNDLE_DIR/check.py" <check> [file]

Exit code 0 means PASS. Messages are printed for the student.
"""
import ast
import contextlib
import io
import os
import random
import re
import runpy
import sys
import types
from typing import NoReturn


def fail(message) -> NoReturn:
    print(f"FAIL: {message}")
    sys.exit(1)


def ok(message) -> NoReturn:
    print(f"OK: {message}")
    sys.exit(0)


def parse(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return ast.parse(fh.read(), filename=path)
    except FileNotFoundError:
        fail(f"{path} not found (check the file name)")
    except SyntaxError as exc:
        fail(f"{path} has a syntax error on line {exc.lineno}: {exc.msg}")


def patch_random():
    """Make random predictable: always pick the second-lowest value.

    randint(1, 1000), randrange(1, 1001) and randrange(1000) + 1 all give 2,
    so a guess-the-number game always hides the number 2.
    """
    def randrange(start, stop=None, step=1):
        if stop is None:
            start, stop = 0, start
        return start + step if start + step < stop else start

    random.randrange = randrange
    random.randint = lambda a, b: a + 1 if a < b else a
    random.choice = lambda seq: seq[1] if len(seq) > 1 else seq[0]
    random.random = lambda: 0.001
    random.uniform = lambda a, b: a
    random.shuffle = lambda seq, *args: None


def code_objects(code):
    yield code
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            yield from code_objects(const)


@contextlib.contextmanager
def capture_locals(module, names, found):
    """Save the local variables `names` when a function using them ends.

    This lets e.g. `primes` live inside main() or sieve() instead of at the
    top level. Only functions with one of these variables are watched, so
    the many small calls in a simulation stay fast.
    """
    mon = getattr(sys, "monitoring", None)  # Python 3.12+
    watched = {code for code in code_objects(module) if code is not module
               and set(names) & set(code.co_varnames + code.co_cellvars)}
    if mon is None or not watched:
        yield
        return

    def save(code, *_):
        if code not in watched:
            return
        frame = sys._getframe()
        while frame is not None and frame.f_code is not code:
            frame = frame.f_back
        if frame is not None:
            for name in names:
                if name in frame.f_locals:
                    found[name] = frame.f_locals[name]

    tool, events = mon.PROFILER_ID, mon.events
    mon.use_tool_id(tool, "check.py")
    # Ending normally (return) or by an exception, e.g. sys.exit() in main().
    mon.register_callback(tool, events.PY_RETURN, save)
    mon.register_callback(tool, events.PY_UNWIND, save)
    mon.set_events(tool, events.PY_UNWIND)
    for code in watched:
        mon.set_local_events(tool, code, events.PY_RETURN)
    try:
        yield
    finally:
        mon.set_events(tool, 0)
        for code in watched:
            mon.set_local_events(tool, code, 0)
        mon.register_callback(tool, events.PY_RETURN, None)
        mon.register_callback(tool, events.PY_UNWIND, None)
        mon.free_tool_id(tool)


def execute(path, namespace, capture):
    """Run `path` as __main__ with `namespace` as its globals.

    Variables in `capture` that are not global are taken from the function
    that last held them.
    """
    with open(path, encoding="utf-8") as fh:
        module = compile(fh.read(), path, "exec")
    namespace.update(__name__="__main__", __file__=path)
    found = {}
    try:
        with capture_locals(module, capture, found):
            exec(module, namespace)  # noqa: S102 - running the student script
    finally:
        for name, value in found.items():
            namespace.setdefault(name, value)


def run(path, stdin="", fixed_random=False, capture=()):
    """Run a student script in-process; return (stdout, globals, error).

    `capture` names variables to look for inside functions as well, when
    they are not defined at the top level.
    """
    parse(path)
    if fixed_random:
        patch_random()
    out = io.StringIO()
    old_stdin = sys.stdin
    sys.stdin = io.StringIO(stdin)
    namespace, error = {}, None
    try:
        with contextlib.redirect_stdout(out):
            if capture:
                execute(path, namespace, capture)
            else:
                namespace = runpy.run_path(path, run_name="__main__")
    except (EOFError, SystemExit, KeyboardInterrupt):
        pass  # ran out of input, or the script called exit()
    except Exception as exc:  # noqa: BLE001 - report any crash to the student
        error = exc
    finally:
        sys.stdin = old_stdin
    return out.getvalue(), namespace, error


def has_loop_in_loop(tree, outer, inner):
    for node in ast.walk(tree):
        if isinstance(node, outer):
            for child in ast.walk(node):
                if child is not node and isinstance(child, inner):
                    return True
    return False


def imports(tree, module):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] == module for a in node.names):
                return True
        if isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == module:
                return True
    return False


# --- innlating-2 -----------------------------------------------------------

def triangles(path):
    output, _, error = run(path)
    if error:
        fail(f"{path} crashed: {error!r}")
    rows = [line for line in output.splitlines() if "*" in line]
    if len(rows) != 10:
        fail(f"expected 10 rows of asterisks, found {len(rows)}")
    spans = []
    for n, line in enumerate(rows, start=1):
        groups = list(re.finditer(r"\*+", line.expandtabs()))
        expected = [n, 11 - n, 11 - n, n]
        if [len(g.group()) for g in groups] != expected:
            fail(f"row {n}: expected triangles of {expected} asterisks, "
                 f"found {[len(g.group()) for g in groups]}")
        spans.append([g.span() for g in groups])
    # Triangles 1 and 2 are left-aligned, 3 and 4 right-aligned.
    for t, (edge, side) in enumerate(((0, "left"), (0, "left"),
                                      (1, "right"), (1, "right")), start=1):
        if len({row[t - 1][edge] for row in spans}) != 1:
            fail(f"triangle {t} should be {side}-aligned")
    ok("four triangles side by side")


def nested_for(path):
    if has_loop_in_loop(parse(path), ast.For, ast.For):
        ok("uses nested for loops")
    fail(f"{path} must use nested for loops")


def uses_while(path):
    for node in ast.walk(parse(path)):
        if isinstance(node, ast.While):
            ok("uses a while loop")
    fail(f"{path} must use a while loop")


# --- innlating-3 -----------------------------------------------------------

# Programs may start with a menu ("1. Play") or a "Play? (y/n)" question
# before the first guess, so each game is also tried with those answers first.
START = ("", "1\n", "y\n", "yes\n")
# Lenient about spelling: "to low", "Too low!", "Congratulation".
PHRASES = {"too low": r"\btoo? low", "too high": r"\btoo? high",
           "congratulations": r"congratulation"}


def guess_game(path):
    # The hidden number is 2: guess too low, too high, then correct.
    missing = list(PHRASES)
    for start in START:
        output, _, _ = run(path, start + "1\n3\n2\nno\nn\n0\nq\n",
                           fixed_random=True)
        text = output.lower()
        missing = [p for p, rx in PHRASES.items() if not re.search(rx, text)]
        if not missing:
            ok("hints and congratulations shown")
    fail(f"guessing 1, 3 and then 2 (the hidden number) never printed "
         f"'{missing[0]}'")


def guess_again(path):
    # Win, say yes to another game, win again, then quit.
    for start in START:
        for yes in ("yes", "y", "Y", "1", "ja", "j"):
            output, _, _ = run(path, f"{start}2\n{yes}\n2\nno\nn\n0\nq\n",
                               fixed_random=True)
            if len(re.findall(PHRASES["congratulations"],
                              output.lower())) >= 2:
                ok("the player can choose to play again")
    fail("after winning and answering yes/y to playing again, a second "
         "game could not be won")


RESPONSES = ("very good", "nice work", "keep up the good work", "excellent",
             "no please try again", "wrong try once more", "no keep trying",
             "dont give up")


def words(text):
    """Lowercase, without punctuation: "No, please!" -> "no please"."""
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())


def cai(path):
    # Answer "1" to every prompt (difficulty, operation, answers), possibly
    # after a "Start? (y/n)" question.
    for start in ("", "y\n", "yes\n"):
        output, _, error = run(path, start + "1\n" * 60, fixed_random=True)
        text = words(output)
        if "how much is" in text:
            break
    else:
        fail(f"no 'How much is ...' question was asked"
             + (f" ({path} crashed: {error!r})" if error else ""))
    if not any(r in text for r in RESPONSES):
        fail("answers got none of the responses from the assignment")
    ok("asks questions and responds to answers")


# --- innlating-4 -----------------------------------------------------------

def is_prime(n):
    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def sieve(path):
    _, namespace, error = run(path, capture=("primes",))
    if error:
        fail(f"{path} crashed: {error!r}")
    primes = namespace.get("primes")
    if not isinstance(primes, list) or len(primes) != 1000:
        fail("expected a 1000-element list named 'primes' (at the top "
             "level or inside a function)")
    for i in range(2, 1000):
        if bool(primes[i]) != is_prime(i):
            fail(f"primes[{i}] is {primes[i]}, but {i} is "
                 f"{'' if is_prime(i) else 'not '}a prime")
    ok("primes[i] is True exactly for the primes below 1000")


FACES = ("Ace|Deuce|Two|Three|Four|Five|Six|Seven|Eight|Nine|Ten|Jack|Queen"
         "|King|10|[2-9]")
# \s+ around "of": padded faces like f"{face:<5} of {suit}" print "Ace   of".
CARD = re.compile(rf"\b({FACES})\s+of\s+(Hearts|Diamonds|Clubs|Spades)\b",
                  re.IGNORECASE)


def deal(path):
    output, _, error = run(path)
    if error:
        fail(f"{path} crashed: {error!r}")
    return output


def cards(path):
    output = deal(path)
    found = CARD.findall(output)
    if len(found) != 52 or len(set(found)) != 52:
        fail(f"expected 52 different cards like 'Ace of Hearts', found "
             f"{len(set(found))} different out of {len(found)}")
    rows = [CARD.findall(line) for line in output.splitlines()]
    rows = [r for r in rows if r]
    if [len(r) for r in rows] != [4] * 13:
        fail("expected 13 rows of 4 cards")
    ok("all 52 cards in four columns")


def shuffled(path):
    if deal(path) == deal(path):
        fail("two runs printed the same order; is the deck shuffled?")
    ok("the deck is shuffled")


def has_function(path, name):
    for node in ast.walk(parse(path)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ok(f"defines {name}()")
    fail(f"{path} must define a function named {name}")


def craps_dicts(path):
    _, namespace, error = run(path, capture=("wins", "losses"))
    if error:
        fail(f"{path} crashed: {error!r}")
    wins, losses = namespace.get("wins"), namespace.get("losses")
    if not isinstance(wins, dict) or not isinstance(losses, dict):
        fail("expected dictionaries named 'wins' and 'losses' (at the "
             "top level or inside a function)")
    total = sum(wins.values()) + sum(losses.values())
    if total != 1_000_000:
        fail(f"wins and losses add up to {total} games, not 1000000")
    ok("wins and losses cover 1000000 games")


def craps_summary(path):
    output, _, error = run(path)
    if error:
        fail(f"{path} crashed: {error!r}")
    # Accept both 49.29% and 49,29%.
    percents = [float(p.replace(",", "."))
                for p in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", output)]
    checks = (("winning percentage (about 49.3%)", 48.8, 49.8),
              ("losing percentage (about 50.7%)", 50.2, 51.2),
              ("cumulative 100%", 99.9, 100.1))
    for label, low, high in checks:
        if not any(low <= p <= high for p in percents):
            fail(f"no {label} found in the summary")
    ok("summary shows win/loss percentages and reaches 100%")


# --- innlating-5 -----------------------------------------------------------

def uses_numpy(*paths):
    for path in paths:
        if not imports(parse(path), "numpy"):
            fail(f"{path} must use numpy")
    ok("numpy is used")


# --- verkaetlan --------------------------------------------------------------
# The project has no fixed file names, so these checks scan every .py file
# under the given folder (normally ".", the student's repository).

SKIP_DIRS = {"venv", "env", "__pycache__", "site-packages"}


def python_files(folder):
    paths = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs
                         if d not in SKIP_DIRS and not d.startswith("."))
        paths += [os.path.join(root, f) for f in sorted(files)
                  if f.endswith(".py")]
    if not paths:
        fail("no .py files found in the repository")
    return paths


def called_from(tree, module):
    """Names of the module's functions that the code calls.

    Handles `import re`, `import re as r` and `from re import split`.
    """
    aliases, direct = set(), {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name == module:
                    aliases.add(a.asname or a.name)
        elif isinstance(node, ast.ImportFrom) and node.module == module:
            for a in node.names:
                direct[a.asname or a.name] = a.name
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if (isinstance(func, ast.Attribute)
                and isinstance(func.value, ast.Name)
                and func.value.id in aliases):
            names.add(func.attr)
        elif isinstance(func, ast.Name) and func.id in direct:
            names.add(direct[func.id])
    return names


def project_calls(folder, module):
    names = set()
    for path in python_files(folder):
        names |= called_from(parse(path), module)
    return names


REGEX_FUNCTIONS = {"match", "fullmatch", "search", "findall", "finditer",
                   "split", "sub", "subn", "compile"}


def uses_regex(folder):
    if not project_calls(folder, "re") & REGEX_FUNCTIONS:
        fail("no regular expressions found: Part 3 must use the re module "
             "(e.g. re.match or re.split)")
    ok("the re module is used")


def uses_json(folder):
    names = project_calls(folder, "json")
    if not names & {"dump", "dumps"}:
        fail("nothing is written as JSON (json.dump or json.dumps)")
    if not names & {"load", "loads"}:
        fail("no JSON is read back (json.load or json.loads)")
    ok("JSON is both written and read")


def opens_file(node):
    for child in ast.walk(node):
        if (isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                and child.func.id == "open"):
            return True
    return False


def file_errors(folder):
    for path in python_files(folder):
        for node in ast.walk(parse(path)):
            if (isinstance(node, ast.Try) and node.handlers
                    and any(opens_file(stmt) for stmt in node.body)):
                ok("files are opened inside try/except")
    fail("no open() inside a try block with an except: file handling "
         "must catch exceptions")


CHECKS = {
    "triangles": triangles,
    "nested-for": nested_for,
    "uses-while": uses_while,
    "guess-game": guess_game,
    "guess-again": guess_again,
    "cai": cai,
    "sieve": sieve,
    "cards": cards,
    "shuffled": shuffled,
    "initialize-deck": lambda p: has_function(p, "initialize_deck"),
    "craps-dicts": craps_dicts,
    "craps-summary": craps_summary,
    "uses-numpy": uses_numpy,
    "uses-regex": uses_regex,
    "uses-json": uses_json,
    "file-errors": file_errors,
}

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in CHECKS:
        sys.exit(f"usage: check.py {{{'|'.join(CHECKS)}}} FILE...")
    CHECKS[sys.argv[1]](*sys.argv[2:])
