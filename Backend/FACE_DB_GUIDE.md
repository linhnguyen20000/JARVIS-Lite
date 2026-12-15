# JARVIS-Lite: managing the people database

All commands run from the `Backend` folder inside the virtual environment:

```powershell
cd ...\JARVIS-Lite\Backend
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Changes to the database are picked up by the running server automatically. No restart is needed.

## Who can be enrolled

- Public figures, using photos shown on a screen or found on Wikipedia/Wikimedia Commons.
- People who have agreed to be in the database.

Only a numeric face embedding is stored, never the photo. Faces that do not match anyone are shown as Unknown and are never saved.

## Start the system

Terminal 1 (backend):
```powershell
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

Terminal 2 (tunnel to the headset):
```powershell
ngrok http --url=reconvene-motivate-creature.ngrok-free.dev 8000
```

Check it works: open `https://reconvene-motivate-creature.ngrok-free.dev/health` in a browser.

## Option 1: enroll public figures in bulk from Wikipedia

Finds each person's Wikipedia page, downloads the main photo, enrolls the face and stores a short bio.

```powershell
python facecli.py bulk "Zendaya" "Keanu Reeves" "Taylor Swift"
python facecli.py bulk --file names.txt        # one name per line, lines starting with # are ignored
```

Read the summary at the end. It lists each name as enrolled, already enrolled or skipped. Check the page title is the person you meant. Common names can match the wrong page, so use full names.

A person is skipped when their page has no photo or no face (wide shot, small face, sunglasses, or profile angle) could be detected in it. Use Option 2 for them.

## Option 2: enroll manually with your own photos

```powershell
python facecli.py enroll "Exact Name" --wiki auto photo1.jpg photo2.jpg
```

- Use 2 or 3 clear photos: face large, front-facing, good light, no sunglasses.
- `--wiki auto` searches Wikipedia by the name and stores the bio. It prints the page it used. To force a page, use `--wiki "Exact Page Title"`.
- To enroll without Wikipedia, use `--info "any text to show on the HUD"` instead.
- Adding more photos for an existing name improves matching. Use the same name each time.

## Other commands

```powershell
python facecli.py list                                  # who is enrolled
python facecli.py setinfo "Name" --wiki auto            # add or fix a bio
python facecli.py setinfo "Name" --info "custom text"
python facecli.py identify test.jpg --save out.jpg      # test one photo, saves an annotated copy
python facecli.py delete "Name"                         # remove a person and their data
```

Use the exact name shown by `list` every time.

## Run the accuracy test

Folder layout, inside `Backend`:

```
eval_photos\
  known\
    Zendaya\               <- test photos of an enrolled person (folder name = enrolled name)
    Robert Downey Jr.\
  unknown\                 <- photos of people who are NOT enrolled
```

- Test photos must be different from the photos used to enroll.
- Each photo should have one main face.
- Never put an enrolled person in `unknown`.

```powershell
python evaluate.py
```

It prints accuracy, wrong-person and false-match rates, a threshold table and similarity statistics, and writes `eval_results.csv`.

## Tips for live testing on the headset

- Show a photo on a phone or laptop, full screen, brightness up, 30 to 60 cm from the headset.
- Avoid glare and screen patterns. Use photos that differ from the enrollment photos.
- If faces are not picked up, lower Min Face Width Fraction on the FaceScanner component (try 0.04).
- Match threshold is 0.363 cosine similarity. Raise it for fewer false matches, lower it for fewer misses.

## Troubleshooting

| Problem | Fix |
|---|---|
| `cv2` not found | Activate the venv, then `pip install -r requirements.txt` |
| Model file not found | Put the two ONNX files in `Backend\models` |
| "no face found" on a photo | Use a closer, front-facing photo |
| Wrong Wikipedia page | `delete "Name"`, then `enroll "Name" --wiki "Exact Title" photos...` |
| Headset cannot reach server | Check uvicorn and ngrok are both running and the laptop is awake |

## Limitations

Showing a photo of an enrolled person on a screen is recognized the same as the real person. There is no liveness check, so the system can be fooled by a photo. Matching quality depends on lighting, angle and distance.
