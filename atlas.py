#!/usr/bin/env python3
"""Interactive vertex-degree searches for plantri 5.8. Python 3.8+."""
import argparse
import sys
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import textwrap
from collections import Counter
from contextlib import ExitStack, contextmanager
from fractions import Fraction
from pathlib import Path

def contributions(degrees, budget, rules, cap):
    states = {(0, 0)}
    for d in degrees:
        weight = abs(6-d)
        low, high = rules[d]
        following = set()
        for curvature, size in states:
            limit = (budget-curvature)//weight
            if high is not None:
                limit = min(limit, high)
            if cap is not None:
                limit = min(limit, cap-size)
            for count in range(low, limit+1):
                following.add((curvature+weight*count, size+count))
        states = following
    return states

def max_sum(degrees, rules):
    if any(rules[d][1] is None for d in degrees):
        return None
    return sum(abs(6-d)*rules[d][1] for d in degrees)

def candidate_sizes(rules, floor, cap):
    positive = [3, 4, 5]
    negative = [d for d in rules if d > 6]
    p, q = max_sum(positive, rules), max_sum(negative, rules)
    if q is None and p is None:
        raise ValueError("No finite Euler size bound. Bound the degree counts or set N_MAX.")
    budget = q if p is None else p-12
    if q is not None:
        budget = min(budget, q)
    by_curvature = {}
    for weight, size in contributions(negative, budget, rules, cap):
        by_curvature.setdefault(weight, set()).add(size)
    sizes = set()
    lo6, hi6 = rules[6]
    for weight, size in contributions(positive, budget+12, rules, cap):
        for other in by_curvature.get(weight-12, ()):
            if hi6 is None:
                raise ValueError("P6 has no finite Euler bound. Bound P6 or set N_MAX.")
            base = size+other
            end = base+hi6 if cap is None else min(cap, base+hi6)
            sizes.update(range(max(floor, base+lo6), end+1))
    return sorted(sizes)

def planar_points(adj):
    # Tutte drawing: pin a triangular face; every interior point is the
    # average of its neighbors. Consecutive neighbors bound a face.
    outer = (1, adj[1][0], adj[1][1])
    points = dict(zip(outer, [(36, 650), (764, 650), (400, 42)]))
    inside = [v for v in adj if v not in points]
    index = {v: i for i, v in enumerate(inside)}
    m = len(inside)
    rows = [[Fraction(0) for _ in range(m + 2)] for _ in inside]
    for i, v in enumerate(inside):
        row = rows[i]
        row[i] = Fraction(len(adj[v]))
        for w in adj[v]:
            if w in points:
                row[m] += points[w][0]
                row[m+1] += points[w][1]
            else:
                row[index[w]] -= 1
    # The reduced graph Laplacian is positive definite (nonzero pivots).
    for i in range(m):
        for j in range(i+1, m):
            if rows[j][i]:
                factor = rows[j][i] / rows[i][i]
                for k in range(i+1, m+2):
                    rows[j][k] -= factor * rows[i][k]
    for i in reversed(range(m)):
        points[inside[i]] = tuple(
            (rows[i][m+axis] - sum(rows[i][j]*points[inside[j]][axis]
                                    for j in range(i+1, m))) / rows[i][i]
            for axis in (0, 1))
    return {v: (float(x), float(y)) for v, (x, y) in points.items()}


def degree_terms(vector):
    return [(degree, count) for degree, count in enumerate(vector, 3) if count]


def vector_label(vector):
    counts = ", ".join(f"P{degree}={count}" for degree, count in degree_terms(vector))
    return f"P = {tuple(vector)} | {counts}"


def plot_path(n, vector, realization):
    terms = [f"P{degree}-{count}" for degree, count in degree_terms(vector)]
    # Split exceptionally long names only between whole degree-count terms.
    parts = [f"n{n}"]
    for term in terms:
        if len(parts[-1]) + len(term) > 200:
            parts.append(term)
        else:
            parts[-1] += "_" + term
    parts[-1] += f"_r{realization:06d}.svg"
    return Path("plots", *parts)


def draw_svg(path, graph_id, adj, edges, vector, realization):
    xy = planar_points(adj)
    caption = [f"{graph_id}  |  Realization {realization} of this P-vector"]
    caption += textwrap.wrap(f"P3 through P{len(vector)+2} = {vector}", width=85)
    caption += textwrap.wrap("Vertex counts: " + ", ".join(
        f"degree {d}: {count}" for d, count in degree_terms(vector)), width=85)
    height = 704 + 22 * len(caption)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<title>{graph_id} | P-vector {vector}</title>',
             '<g stroke="#416176" fill="none">']
    for u, v in edges:
        x, y = xy[u]
        a, b = xy[v]
        parts.append(f'<path d="M{x} {y} L{a} {b}"/>')
    parts.append('</g><g text-anchor="middle" font-family="sans-serif">')
    for v, (x, y) in xy.items():
        gap = min(math.hypot(x-a, y-b) for w, (a, b) in xy.items() if v != w)
        radius = min(13, gap * .24)
        parts.append(f'<g><title>Vertex {v}, degree {len(adj[v])}</title>'
                     f'<circle cx="{x}" cy="{y}" r="{radius}" fill="#153f55"/>'
                     f'<text x="{x}" y="{y}" dy=".34em" font-size="{radius}" fill="white">{v}</text></g>')
    for i, line in enumerate(caption):
        parts.append(f'<text x="400" y="{695+22*i}" font-size="15">{line}</text>')
    parts.append('</g></svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


@contextmanager
def log_search(path):
    with path.open("x", encoding="utf-8", buffering=1) as log:
        def report(message):
            print(message, file=log, flush=True)
            print(message, flush=True)

        try:
            yield report
        except KeyboardInterrupt:
            report("Status: interrupted")
            raise
        except Exception as error:
            report(f"Status: incomplete ({error})")
            raise


@contextmanager
def plantri_stream(command, report):
    report("Command: " + shlex.join(command))
    # Keep diagnostics separate from binary graph records, without a second pipe.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as diagnostics:
        try:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=diagnostics) as proc:
                try:
                    yield proc.stdout
                except BaseException:
                    proc.kill()
                    raise
                if proc.wait():
                    raise ValueError(f"plantri exited with status {proc.returncode}; enumeration incomplete.")
        finally:
            diagnostics.seek(0)
            for line in diagnostics:
                message = line.strip()
                if message and message.split() != command:
                    report(f"plantri: {message}")


def enumerate_family(name, specs, rules, sizes, floor, cap, mode, output, binary, direct=False):
    degrees = sorted(rules)
    with ExitStack() as stack:
        export = mode != "count"
        output.mkdir(parents=True, exist_ok=True)
        run = output if direct else Path(tempfile.mkdtemp(prefix="run-", dir=output))
        marker = run / "INCOMPLETE"
        marker.touch(exist_ok=False)
        if direct and any(os.path.lexists(run / f) for f in ("search.log", "search.json", "graphs.jsonl", "plots")):
            marker.unlink()
            raise ValueError(f"Export files already exist in {run}. Choose a fresh output folder.")
        settings = {"family": name, "degree_rules": specs, "candidate_sizes": sizes,
                    "n_min": floor, "n_max": cap, "mode": mode}
        (run / "search.json").write_text(json.dumps(settings, indent=2) + "\n")
        report = stack.enter_context(log_search(run / "search.log"))
        report(f"Search: {name}")
        report("Degree rules: " + describe(specs))
        report(f"Vertex bounds: {floor} to {cap if cap is not None else 'automatic'} | Mode: {mode}")
        report(f"Output directory: {run}")
        report("Candidate vertex counts: " + " ".join(map(str, sizes)) if sizes else
               "No candidate sizes satisfy the restrictions and Euler equation.")
        report(f"Vector entries: P3 through P{max(degrees)}")
        if export:
            listing = stack.enter_context((run / "graphs.jsonl").open("w", encoding="utf-8"))
            if mode == "plots":
                (run / "plots").mkdir()
        for n in sizes:
            # Headerless planar code: size byte, 2E neighbor bytes, n zero delimiters.
            # In a sphere triangulation E=3n-6, so each record has the same length.
            if n > 255:
                raise ValueError(f"Search incomplete at n={n}: single-byte planar code supports up to 255 vertices.")
            options = ["-h"] + (["-m4"] if rules[3][1] == 0 else [])
            length = 7*n-11
            serial = 0
            matches = Counter()
            with plantri_stream([str(binary), *options, str(n)], report) as stream:
                while record := stream.read(length):
                    if len(record) != length or record[0] != n or record[-1] != 0:
                        raise ValueError(f"Invalid planar-code record at n={n}")
                    lists = record[1:-1].split(b"\0")
                    if len(lists) != n:
                        raise ValueError(f"Invalid adjacency lists at n={n}")
                    counts = Counter(map(len, lists))
                    if counts.keys() - rules.keys():
                        continue
                    if all(lo <= counts[d] and (hi is None or counts[d] <= hi)
                           for d, (lo, hi) in rules.items()):
                        key = tuple(counts[d] for d in degrees)
                        matches[key] += 1
                        if export:
                            serial += 1
                            graph_id = f"n{n}-g{serial:06d}"
                            adj = {v: list(neighbors) for v, neighbors in enumerate(lists, 1)}
                            edges = [(u,v) for u in adj for v in adj[u] if u < v]
                            vector = tuple(counts[d] for d in range(3, max(degrees)+1))
                            graph = dict(id=graph_id, n=n, p_vector=vector, edges=edges,
                                         clockwise_neighbors=adj, vector_realization=matches[key],
                                         degree_counts=dict(degree_terms(vector)))
                            if mode == "plots":
                                relative = plot_path(n, vector, matches[key])
                                graph["plot"] = relative.as_posix()
                                path = run / relative
                                path.parent.mkdir(parents=True, exist_ok=True)
                                draw_svg(path, graph_id, adj, edges, vector, matches[key])
                            listing.write(json.dumps(graph, separators=(",", ":")) + "\n")
            report(f"n={n}  total={sum(matches.values())}")
            for key, count in sorted(matches.items()):
                present = dict(zip(degrees, key))
                vector = tuple(present.get(d, 0) for d in range(3, max(degrees)+1))
                report(f"  {vector_label(vector)} | realizations={count}")
        if export:
            listing.close()
            report(f"Saved {run / 'graphs.jsonl'}")
        report("Status: complete")
        marker.unlink()

DEFAULT = {3: "0", 4: "*", 5: "*", 6: "0", 7: "1"}
BASE = DEFAULT.copy()  # Family presets start without exceptional vertices.
BASE[7] = "0"


def family(name, changes, base=BASE):
    return name, {**base, **{d: str(v) for d, v in changes.items()}}


def limits(spec, cap):
    if spec == "*":
        return 0, cap
    if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", spec):
        raise ValueError("Use an exact count, an inclusive range such as 0-2, or *.")
    ends = spec.split("-")
    lo, hi = int(ends[0]), int(ends[-1])
    if hi < lo:
        raise ValueError("The upper count must be at least the lower count.")
    return lo, hi if cap is None else min(cap, hi)


def read_number(prompt, minimum, default):
    value = input(f"{prompt} [{default}]: ").strip()
    n = int(value or default)
    if n < minimum:
        raise ValueError(f"Enter an integer of at least {minimum}.")
    return n


def presets():
    print("""
  1  Original one-heptagon dual family (P7=1)
  2  Octagonal bipyramid test (one known graph)
  3  Sweep P7 upward, then P3 from zero for each P7
  4  Sweep P6 with one degree-7 vertex
  5  One or more vertices of a chosen high degree; sweep P3
  6  Mixed high degrees (7+8, 7+9, 8+9, 7+7+8)
  7  Equal Euler contribution: 7+7+7 vs 7+8 vs 9
  8  All triangulations through a chosen vertex count
  0  Back""")
    c = input("Preset: ").strip()
    if c == "0":
        return
    if c == "1":
        return [("original", DEFAULT.copy())], None
    if c == "2":
        return [family("bipyramid", {4: 8, 5: 0, 8: 2})], None
    if c == "3":
        top = read_number("Largest P7", 1, 2)
        return [family(f"P7_{k}_P3_{j}", {7:k, 3:j})
                for k in range(1, top+1) for j in range((12+k)//3+1)], None
    if c == "4":
        top = read_number("Largest P6", 0, 3)
        p3 = read_number("Fixed P3", 0, 0)
        return [family(f"P3_{p3}_P6_{k}_P7_1", {3:p3, 6:k, 7:1})
                for k in range(top+1)], None
    if c == "5":
        degree = read_number("High degree", 7, 8)
        count = read_number("Number of vertices of this degree", 1, 1)
        return [family(f"P{degree}_{count}_P3_{j}", {degree:count, 3:j})
                for j in range((12+(degree-6)*count)//3+1)], None
    if c == "6":
        return [family(f"P{a}_{k}_P{b}_1",{a:k,b:1})
                for a,k,b in [(7,1,8),(7,1,9),(8,1,9),(7,2,8)]], None
    if c == "7":
        return [family(label,{3:1,4:4,5:4,**extra}) for label,extra in
                [("three_7",{7:3}),("7_and_8",{7:1,8:1}),("one_9",{9:1})]], None
    if c == "8":
        n = read_number("Maximum vertices", 4, 9)
        if n > 255:
            raise ValueError("The planar-code reader supports at most 255 vertices.")
        return [family(f"atlas_to_{n}",{d:"*" for d in range(3,n)},base=dict.fromkeys(range(3,8),"0"))], n
    raise ValueError("Choose a listed preset.")


def describe(specs):
    return " ".join(f"P{d}={specs[d]}" for d in sorted(specs))


def edit(current):
    print("Enter changes such as P3=0-2 P7=0 P8=1, or a full vector such as (0,8,0,0,0,2).")
    line = input("Degree rules [Enter to return]: ").strip()
    if not line:
        return
    if line.startswith("(") and line.endswith(")"):
        specs = {d: v.strip() for d,v in enumerate(line[1:-1].split(","),3)}
        for d in range(3,8):
            specs.setdefault(d,"0")
    else:
        specs = current.copy()
        for token in line.split():
            match = re.fullmatch(r"[Pp]([1-9][0-9]*)=(.+)",token)
            if not match or int(match[1]) < 3:
                raise ValueError(f"Invalid degree assignment: {token}")
            specs[int(match[1])] = match[2]
    for spec in specs.values():
        limits(spec,None)
    return specs


def plan(jobs, floor, cap):
    result = []
    for name, specs in jobs:
        rules = {d:limits(spec,cap) for d,spec in specs.items()}
        sizes = candidate_sizes(rules, floor, cap)
        print(f"  {name}  {describe(specs)}\n    Candidate n: {', '.join(map(str,sizes)) or 'none'}")
        result.append((name, specs, rules, sizes))
    return result


def inspect_run(folder):
    settings=json.loads((folder/"search.json").read_text())
    print("Degree rules:", describe({int(k):v for k,v in settings["degree_rules"].items()}))
    if (folder/"search.log").is_file():
        print("Search log:", folder/"search.log")
    if not (folder/"graphs.jsonl").is_file():
        return
    print("Graph list:", folder/"graphs.jsonl")
    needle=input("Filter by full vector, e.g. (0,8,0,0,0,2), or Enter for all: ").strip()
    vector=None if not needle else [int(x.strip()) for x in needle.strip("()").split(",")]
    count=0
    with (folder/"graphs.jsonl").open() as records:
        for line in records:
            graph=json.loads(line)
            if vector is not None and graph["p_vector"]!=vector:
                continue
            count+=1
            print(graph["id"], vector_label(graph["p_vector"]),
                  folder/graph["plot"] if "plot" in graph else "")
            if count%20==0 and input("Next 20? [Enter / q]: ").strip().lower()=="q":
                return
    print(f"{count} matching graph(s).")


def main():
    jobs = [("original", DEFAULT.copy())]
    direct = True
    mode, output = "plots", Path("graphs/curr").resolve()
    binary = Path(__file__).resolve().with_name("plantri")
    if not binary.is_file():
        binary = Path(shutil.which("plantri") or "./plantri").resolve()
    floor, cap = 4, None
    while True:
        print("\nPLANTRI DEGREE SEARCH")
        print(describe(jobs[0][1]) if len(jobs)==1 else f"{len(jobs)} families selected")
        print(f"Vertices: {floor} to {cap or 'automatic'} | Output: {mode} | Folder: {output} | Layout: {'direct' if direct else 'nested'}")
        print("1 Degree rules / exact vector    2 Presets and sweeps\n"
              "3 Vertex bounds                 4 Output mode\n"
              "5 Output folder                 6 plantri executable\n"
              "7 Preview candidate sizes       8 Run search\n"
              "9 View saved runs              10 Toggle direct output layout\n0 Quit")
        try:
            c=input("Choice: ").strip()
            if c=="0":
                return
            if c=="1":
                if len(jobs)>1:
                    print("Choose a family to use as the starting point for a single custom search.")
                    for i,(name,_) in enumerate(jobs,1):
                        print(i,name)
                    i=read_number("Family number",1,1)-1
                    if i>=len(jobs):
                        raise ValueError("Family number outside the list.")
                else:
                    i=0
                specs=edit(jobs[i][1])
                if specs:
                    jobs=[("custom",specs)]
            elif c=="10":
                direct = not direct
            elif c=="2":
                selection=presets()
                if selection:
                    jobs,cap=selection
                    floor=4
            elif c=="3":
                raw=input("Min and max (e.g. 4 16), or auto to clear: ").split()
                if raw==["auto"]:
                    floor,cap=4,None
                elif len(raw)==2:
                    lo=int(raw[0])
                    hi=None if raw[1]=="auto" else int(raw[1])
                    if lo<4 or (hi is not None and hi<lo):
                        raise ValueError("Use 4 <= min <= max.")
                    floor,cap=lo,hi
                else:
                    raise ValueError("Use two bounds or auto.")
            elif c=="4":
                modes={"1":"count","2":"list","3":"plots"}
                choice=input("1 Counts only   2 JSONL list   3 JSONL list + SVG plots: ").strip()
                if choice not in modes:
                    raise ValueError("Choose 1, 2 or 3.")
                mode=modes[choice]
            elif c in ("5","6"):
                print("Current:",output if c=="5" else binary)
                value=input("New path (Enter to keep): ").strip()
                if value:
                    path=Path(value).expanduser().resolve()
                    if c=="5":
                        if path.exists() and not path.is_dir():
                            raise ValueError("Select a directory.")
                        output=path
                    else:
                        binary=path
            elif c in ("7","8"):
                planned=plan(jobs,floor,cap)
                if c=="8":
                    if any(sizes for _,_,_,sizes in planned) and not (
                            binary.is_file() and os.access(binary,os.X_OK)):
                        raise ValueError(f"Cannot execute {binary}. Set its path with option 6.")
                    for name,specs,rules,sizes in planned:
                        print(f"\nSearching {name}",flush=True)
                        destination = output if direct and len(planned)==1 else output/name
                        enumerate_family(name,specs,rules,sizes,floor,cap,mode,destination,binary,direct)
            elif c=="9":
                runs=sorted((p for pattern in ("search.json","*/search.json","*/run-*/search.json") for p in output.glob(pattern)),key=lambda p:p.stat().st_mtime,reverse=True)
                if not runs:
                    print("No saved runs in this output folder.")
                for index,entry in enumerate(runs,1):
                    folder=entry.parent
                    status="incomplete" if (folder/"INCOMPLETE").exists() else "complete"
                    print(f"{index:3}  {status:10} {folder}")
                if runs:
                    selected=input("Run number to inspect (Enter to return): ").strip()
                    if selected:
                        i=int(selected)-1
                        if not 0 <= i < len(runs):
                            raise ValueError("Choose a listed run.")
                        inspect_run(runs[i].parent)
            else:
                print("Choose a menu number.")
        except (OSError,ValueError) as err:
            print(f"Search menu: {err}")
        except KeyboardInterrupt:
            print("\nCancelled. Any unfinished export is marked INCOMPLETE.")
        except EOFError:
            return


def command_line():
    parser = argparse.ArgumentParser(description="Open the menu with no arguments, or run a scripted search.")
    parser.add_argument("--count", action="store_true", help="run a count-only search")
    parser.add_argument("--list", action="store_true", help="export every match to JSONL")
    parser.add_argument("--plots", action="store_true", help="export JSONL and labeled SVG plots")
    parser.add_argument("--direct", action="store_true", help="write directly into --out")
    parser.add_argument("--out", type=Path, default=Path("graphs/curr"))
    parser.add_argument("--plantri", type=Path, default=Path("./plantri"))
    args = parser.parse_args()
    specs = DEFAULT.copy()
    for name,value in os.environ.items():
        if re.fullmatch(r"P[0-9]+", name):
            degree = int(name[1:])
            if degree < 3 or name != f"P{degree}":
                raise ValueError(f"Invalid degree setting {name}")
            specs[degree] = value
    floor = int(os.getenv("N_MIN") or 4)
    cap = int(os.environ["N_MAX"]) if os.getenv("N_MAX") else None
    if floor < 4 or (cap is not None and cap < floor):
        raise ValueError("Use 4 <= N_MIN <= N_MAX.")
    mode = "plots" if args.plots else "list" if args.list else "count"
    for job in plan([("custom", specs)], floor, cap):
        enumerate_family(*job, floor, cap, mode, args.out, args.plantri.resolve(), args.direct)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        try:
            command_line()
        except (ValueError, OSError) as error:
            sys.exit(str(error))
