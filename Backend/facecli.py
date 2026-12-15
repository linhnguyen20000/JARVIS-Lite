"""Command-line tool for the people database. Run it from the Backend folder.

  python facecli.py enroll "Name" --wiki "Wikipedia_Page_Title" photo1.jpg photo2.jpg
  python facecli.py enroll "Name" --info "any text to show" photo1.jpg
  python facecli.py bulk "Zendaya" "Keanu Reeves" --file names.txt
  python facecli.py setinfo "Name" --wiki "Wikipedia_Page_Title"
  python facecli.py identify test.jpg --save out.jpg
  python facecli.py list
  python facecli.py delete "Name"

For testing, enroll public figures (photos of them shown on a screen are fine),
or people who have agreed to be in the database.
"""
import argparse
import sys

import cv2
import numpy as np

import wiki_lookup
from face_service import FaceService


def load(path):
    img = cv2.imread(path)
    if img is None:
        print(f"  could not read image: {path}")
    return img


def build_info(args):
    """Combine --info and --wiki into the text stored for the person. None on failure."""
    info = args.info or ""
    if getattr(args, "wiki", None):
        page = args.wiki
        try:
            if page.lower() == "auto":
                # search Wikipedia using the person's name, take the top result
                matches = wiki_lookup.search_title(args.name)
                page = matches[0]["title"]
                print(f"Wikipedia search for '{args.name}' found:")
                for i, m in enumerate(matches):
                    print(f"  {'>' if i == 0 else ' '} {m['title']}  -  {m['description']}")
                print(f"Using: {page}  (if wrong, rerun with --wiki \"Exact Title\" from the list)")
            summary = wiki_lookup.fetch_summary(page)
        except (ValueError, OSError) as e:
            print(f"Wikipedia lookup failed: {e}")
            return None
        print(f"Wikipedia page: {summary['title']}  {summary['url']}")
        print("Stored info (check this is the right person):")
        print("  " + summary["text"].replace("\n", "\n  "))
        info = (info + "\n" if info else "") + summary["text"]
    return info


def cmd_enroll(svc, args):
    info = build_info(args)
    if info is None:
        return 1
    added = 0
    for path in args.images:
        img = load(path)
        if img is None:
            continue
        try:
            n_faces = svc.enroll(args.name, info, img)
        except ValueError as e:
            print(f"  {path}: {e}")
            continue
        note = f" ({n_faces} faces seen, used the largest)" if n_faces > 1 else ""
        print(f"  {path}: enrolled{note}")
        added += 1
    print(f"Added {added} photo(s) for {args.name}.")
    return 0


def cmd_bulk(svc, args):
    """Enroll public figures straight from Wikipedia: bio text plus the page's lead photo."""
    names = list(args.names)
    if args.file:
        with open(args.file, encoding="utf-8") as f:
            names += [line.strip() for line in f if line.strip() and not line.startswith("#")]
    if not names:
        print("Give names, or --file names.txt (one per line).")
        return 1

    existing = {p["name"] for p in svc.list_people()}
    report = []
    for query in names:
        print(f"\n== {query}")
        try:
            matches = wiki_lookup.search_title(query)
            top = matches[0]
            summary = wiki_lookup.fetch_summary(top["title"])
        except (ValueError, OSError) as e:
            print(f"  skipped: {e}")
            report.append((query, "skipped", str(e)))
            continue
        name = summary["title"]
        print(f"  page: {name}  ({top['description'] or 'no description'})")
        if name in existing and not args.refresh:
            print("  already enrolled (use --refresh to add this photo again)")
            report.append((query, "already enrolled", name))
            continue
        if not summary["image"]:
            print("  skipped: the page has no lead photo; enroll photos yourself with 'enroll'.")
            report.append((query, "no photo", name))
            continue
        try:
            raw = wiki_lookup.download_image(summary["image"])
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("could not decode the downloaded image")
            svc.enroll(name, summary["text"], img)   # only the face embedding is kept, not the photo
        except (ValueError, OSError) as e:
            print(f"  skipped: {e}")
            report.append((query, "skipped", str(e)))
            continue
        print("  enrolled with 1 photo. Check the bio:")
        print("    " + summary["text"].replace("\n", "\n    "))
        report.append((query, "enrolled", name))

    print("\nSummary")
    for query, status, detail in report:
        print(f"  {status:16s} {query}  ->  {detail}")
    print("\nCheck each page title above is the person you meant. Fix a wrong one with: "
          "delete \"Title\" then enroll with --wiki \"Exact Title\".")
    return 0


def cmd_setinfo(svc, args):
    info = build_info(args)
    if info is None:
        return 1
    if not info:
        print("Nothing to set: give --info and/or --wiki.")
        return 1
    print("Updated." if svc.set_info(args.name, info) else "No such person.")
    return 0


def cmd_identify(svc, args):
    img = load(args.image)
    if img is None:
        return 1
    results = svc.identify(img)
    if not results:
        print("No faces found.")
    for r in results:
        label = r["name"] if r["known"] else "Unknown"
        print(f"{label}  similarity={r['score']}  box={r['box']}  info={r['info']!r}")
        x, y, w, h = r["box"]
        color = (0, 220, 0) if r["known"] else (0, 0, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, f"{label} {r['score']:.2f}", (x, max(y - 8, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if args.save:
        cv2.imwrite(args.save, img)
        print(f"Saved annotated image to {args.save}")
    return 0


def cmd_list(svc, args):
    people = svc.list_people()
    if not people:
        print("Database is empty.")
    for p in people:
        first_line = p["info"].split("\n")[0] if p["info"] else ""
        print(f"{p['name']}  ({p['photos']} photo(s))  {first_line}")


def cmd_delete(svc, args):
    print("Deleted." if svc.delete_person(args.name) else "No such person.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("enroll", help="add photos of a person")
    p.add_argument("name")
    p.add_argument("--info", default="", help="text shown on the HUD for this person")
    p.add_argument("--wiki", help="Wikipedia page title for a short bio (public figures), or 'auto' to search by the name")
    p.add_argument("images", nargs="+")
    p.set_defaults(fn=cmd_enroll)

    p = sub.add_parser("bulk", help="enroll public figures from Wikipedia (bio + lead photo)")
    p.add_argument("names", nargs="*", help="people to look up, e.g. \"Taylor Swift\" \"Zendaya\"")
    p.add_argument("--file", help="text file with one name per line")
    p.add_argument("--refresh", action="store_true", help="add the photo again for people already enrolled")
    p.set_defaults(fn=cmd_bulk)

    p = sub.add_parser("setinfo", help="change the text shown for an enrolled person")
    p.add_argument("name")
    p.add_argument("--info", default="")
    p.add_argument("--wiki")
    p.set_defaults(fn=cmd_setinfo)

    p = sub.add_parser("identify", help="test recognition on a photo")
    p.add_argument("image")
    p.add_argument("--save", help="write an annotated copy of the photo")
    p.set_defaults(fn=cmd_identify)

    p = sub.add_parser("list", help="show enrolled people")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("delete", help="remove a person and their photos")
    p.add_argument("name")
    p.set_defaults(fn=cmd_delete)

    args = parser.parse_args()
    try:
        svc = FaceService()
    except FileNotFoundError as e:
        print(e)
        return 1
    return args.fn(svc, args) or 0


if __name__ == "__main__":
    sys.exit(main())