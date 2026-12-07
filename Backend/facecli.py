"""Command-line tool for the people database. Run it from the Backend folder.

  python facecli.py enroll "Daniel" --info "CS student" photo1.jpg photo2.jpg
  python facecli.py identify test.jpg --save out.jpg
  python facecli.py list
  python facecli.py delete "Daniel"

Only enroll people who have agreed to be in the database.
"""
import argparse
import sys

import cv2

from face_service import FaceService


def load(path):
    img = cv2.imread(path)
    if img is None:
        print(f"  could not read image: {path}")
    return img


def cmd_enroll(svc, args):
    added = 0
    for path in args.images:
        img = load(path)
        if img is None:
            continue
        try:
            n_faces = svc.enroll(args.name, args.info, img)
        except ValueError as e:
            print(f"  {path}: {e}")
            continue
        note = f" ({n_faces} faces seen, used the largest)" if n_faces > 1 else ""
        print(f"  {path}: enrolled{note}")
        added += 1
    print(f"Added {added} photo(s) for {args.name}.")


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
        print(f"{p['name']}  ({p['photos']} photo(s))  {p['info']}")


def cmd_delete(svc, args):
    print("Deleted." if svc.delete_person(args.name) else "No such person.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("enroll", help="add photos of a person")
    p.add_argument("name")
    p.add_argument("--info", default="", help="text shown on the HUD for this person")
    p.add_argument("images", nargs="+")
    p.set_defaults(fn=cmd_enroll)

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
