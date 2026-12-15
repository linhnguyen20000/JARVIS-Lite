"""Score the recognizer on a folder of test photos and print report-ready tables.

Folder layout (run from the Backend folder):

  eval_photos/
    known/
      Adriana Lima/        <- folder name must match the enrolled name exactly
        test1.jpg
        test2.jpg
      Another Person/
        test1.jpg
    unknown/               <- photos of people who are NOT enrolled
      stranger1.jpg
      stranger2.jpg

Use test photos that are DIFFERENT from the ones used to enroll. Then:

  python evaluate.py                  # uses ./eval_photos
  python evaluate.py path\\to\\folder  # or another folder

Writes eval_results.csv with one row per photo.
"""
import csv
import os
import sys

import cv2

from face_service import FaceService, MATCH_THRESHOLD

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
SWEEP = [0.20, 0.25, 0.30, 0.35, 0.363, 0.40, 0.45, 0.50, 0.55, 0.60]


def images_in(folder):
    return sorted(
        os.path.join(folder, f) for f in os.listdir(folder)
        if f.lower().endswith(IMAGE_EXTS)
    )


def best_face(svc, path):
    """Largest face in the photo as an identify() result, or None if no face / unreadable."""
    img = cv2.imread(path)
    if img is None:
        return None
    results = svc.identify(img)
    if not results:
        return None
    return max(results, key=lambda r: r["box"][2] * r["box"][3])


def collect(svc, root):
    rows = []  # dicts: path, truth ('Name' or None for unknown), result or None
    known_dir = os.path.join(root, "known")
    unknown_dir = os.path.join(root, "unknown")

    if os.path.isdir(known_dir):
        for person in sorted(os.listdir(known_dir)):
            folder = os.path.join(known_dir, person)
            if os.path.isdir(folder):
                for path in images_in(folder):
                    rows.append({"path": path, "truth": person, "result": best_face(svc, path)})
    if os.path.isdir(unknown_dir):
        for path in images_in(unknown_dir):
            rows.append({"path": path, "truth": None, "result": best_face(svc, path)})
    return rows


def norm(name):
    """Compare names ignoring case, spaces and punctuation (Windows drops a trailing '.' from folder names)."""
    return "".join(ch for ch in (name or "").lower() if ch.isalnum())


def pct(n, d):
    return f"{100.0 * n / d:5.1f}%" if d else "  n/a "


def summarize(rows):
    known = [r for r in rows if r["truth"] is not None]
    unknown = [r for r in rows if r["truth"] is None]
    n_known, n_unknown = len(known), len(unknown)

    no_face_k = sum(1 for r in known if r["result"] is None)
    no_face_u = sum(1 for r in unknown if r["result"] is None)
    k = [r for r in known if r["result"] is not None]
    u = [r for r in unknown if r["result"] is not None]

    print(f"\nPhotos: {n_known} of enrolled people, {n_unknown} of non-enrolled people")
    print(f"No face detected: {no_face_k} (enrolled), {no_face_u} (non-enrolled)\n")

    print(f"LENIENT results at the default threshold ({MATCH_THRESHOLD}) - photos with no detected face count as misses (enrolled) or as Unknown (non-enrolled):")
    correct = sum(1 for r in k if r["result"]["known"] and norm(r["result"]["name"]) == norm(r["truth"]))
    wrong = sum(1 for r in k if r["result"]["known"] and norm(r["result"]["name"]) != norm(r["truth"]))
    missed = sum(1 for r in k if not r["result"]["known"])
    print(f"  Enrolled people, correctly identified : {correct:3d} / {n_known}  ({pct(correct, n_known)})")
    print(f"  Enrolled people, wrong person named   : {wrong:3d} / {n_known}  ({pct(wrong, n_known)})")
    print(f"  Enrolled people, called Unknown       : {missed:3d} / {n_known}  ({pct(missed, n_known)})")
    print(f"  (no face found, counted as a miss     : {no_face_k:3d} / {n_known})")
    false_accept = sum(1 for r in u if r["result"]["known"])
    print(f"  Non-enrolled, correctly Unknown       : {n_unknown - false_accept - 0:3d} / {n_unknown}  "
          f"({pct(n_unknown - false_accept, n_unknown)})  [no-face photos count as Unknown]")
    print(f"  Non-enrolled, wrongly matched to someone: {false_accept:3d} / {n_unknown}  ({pct(false_accept, n_unknown)})")

    nk, nu = len(k), len(u)
    print(f"\nSTRICT results at the default threshold ({MATCH_THRESHOLD}) - photos with no detected face left out:")
    print(f"  Photos used: {nk} of enrolled people, {nu} of non-enrolled people")
    print(f"  Enrolled people, correctly identified : {correct:3d} / {nk}  ({pct(correct, nk)})")
    print(f"  Enrolled people, wrong person named   : {wrong:3d} / {nk}  ({pct(wrong, nk)})")
    print(f"  Enrolled people, called Unknown       : {missed:3d} / {nk}  ({pct(missed, nk)})")
    print(f"  Non-enrolled, correctly Unknown       : {nu - false_accept:3d} / {nu}  ({pct(nu - false_accept, nu)})")
    print(f"  Non-enrolled, wrongly matched         : {false_accept:3d} / {nu}  ({pct(false_accept, nu)})")

    print("\nLENIENT threshold sweep (higher = stricter):")
    print("  threshold | enrolled correct | enrolled wrong | enrolled missed | non-enrolled falsely matched")
    for t in SWEEP:
        c = sum(1 for r in k if r["result"]["score"] >= t and norm(r["result"].get("best_name")) == norm(r["truth"]))
        w = sum(1 for r in k if r["result"]["score"] >= t and norm(r["result"].get("best_name")) != norm(r["truth"]))
        m = n_known - c - w
        fa = sum(1 for r in u if r["result"]["score"] >= t)
        print(f"   {t:>6.3f}   |   {pct(c, n_known)}        |   {pct(w, n_known)}      |   {pct(m, n_known)}       |   {pct(fa, n_unknown)}")

    print("\nSTRICT threshold sweep (no-face photos left out):")
    print("  threshold | enrolled correct | enrolled wrong | enrolled missed | non-enrolled falsely matched")
    for t in SWEEP:
        c = sum(1 for r in k if r["result"]["score"] >= t and norm(r["result"].get("best_name")) == norm(r["truth"]))
        w = sum(1 for r in k if r["result"]["score"] >= t and norm(r["result"].get("best_name")) != norm(r["truth"]))
        m = nk - c - w
        fa = sum(1 for r in u if r["result"]["score"] >= t)
        print(f"   {t:>6.3f}   |   {pct(c, nk)}        |   {pct(w, nk)}      |   {pct(m, nk)}       |   {pct(fa, nu)}")

    scores_same = [r["result"]["score"] for r in k if norm(r["result"].get("best_name")) == norm(r["truth"])]
    scores_diff = [r["result"]["score"] for r in u]
    if scores_same:
        print(f"\nSimilarity, enrolled person vs their own enrollment: "
              f"mean {sum(scores_same)/len(scores_same):.3f}, min {min(scores_same):.3f}")
    if scores_diff:
        print(f"Similarity, non-enrolled people vs closest enrolled:   "
              f"mean {sum(scores_diff)/len(scores_diff):.3f}, max {max(scores_diff):.3f}")


def write_csv(rows, path="eval_results.csv"):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "truth", "face_found", "predicted", "closest_enrolled", "similarity"])
        for r in rows:
            res = r["result"]
            w.writerow([
                os.path.relpath(r["path"]),
                r["truth"] or "(not enrolled)",
                "yes" if res else "no",
                (res["name"] if res and res["known"] else "Unknown") if res else "",
                res.get("best_name", "") if res else "",
                res["score"] if res else "",
            ])
    print(f"\nPer-photo results written to {path}")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "eval_photos"
    if not os.path.isdir(root):
        print(f"Folder not found: {root}\nSee the layout at the top of evaluate.py.")
        return 1
    try:
        svc = FaceService()
    except FileNotFoundError as e:
        print(e)
        return 1
    rows = collect(svc, root)
    if not rows:
        print("No photos found. Put test photos under eval_photos\\known\\<Name>\\ and eval_photos\\unknown\\.")
        return 1
    summarize(rows)
    write_csv(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
