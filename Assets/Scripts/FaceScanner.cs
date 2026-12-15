using System;
using System.Collections.Generic;
using System.Text;
using System.Threading.Tasks;
using TMPro;
using UnityEngine;

/// <summary>
/// Continuously grabs passthrough camera frames, sends them to the backend's
/// /recognize endpoint, and shows who is in view (and close enough) on a text panel.
/// Unknown faces are never stored anywhere; they are simply not shown.
/// </summary>
public class FaceScanner : MonoBehaviour
{
    [Header("References")]
    public QuestPassthroughManager passthrough;   // supplies camera frames
    public TMP_Text outputText;                   // the HUD text to fill in

    [Header("Server")]
    public string serverUrl = "https://reconvene-motivate-creature.ngrok-free.dev";

    [Header("Scanning")]
    [Min(0.2f)] public float scanIntervalSeconds = 0.7f;
    [Tooltip("Ignore faces narrower than this fraction of the frame width (acts as a distance limit).")]
    [Range(0.02f, 0.5f)] public float minFaceWidthFraction = 0.08f;
    [Tooltip("Frames are shrunk to this width before sending.")]
    public int sendWidth = 640;
    [Range(30, 95)] public int jpegQuality = 80;

    [Header("Stability")]
    [Tooltip("A person must be matched in this many scans in a row before they are shown.")]
    public int confirmScans = 2;
    [Tooltip("Keep showing someone for this long after they were last seen.")]
    public float holdSeconds = 2f;
    public bool showUnknown = false;
    public string idleText = "Scanning...";
    [Tooltip("Show the last and average scan time on the HUD (handy for screenshots and the report).")]
    public bool showLatency = true;

    [Header("Editor testing (no headset needed)")]
    [Tooltip("Optional: in the Unity editor, send this photo instead of the camera. Needs Read/Write enabled and Compression: None in its import settings.")]
    public Texture2D editorTestImage;

    [Header("Debug")]
    public bool debugLogging = true;

    class Seen
    {
        public int hits;
        public bool confirmed;
        public float lastSeen;
        public string info;
    }

    readonly Dictionary<string, Seen> seen = new Dictionary<string, Seen>();
    Texture2D scratch;
    long lastMs;
    long totalMs;
    int scanCount;

    void Log(string msg)
    {
        if (debugLogging)
            Debug.Log("[FaceScanner] " + msg);
    }

    async void Start()
    {
        SetText("Starting camera...");
        var token = destroyCancellationToken;

        try
        {
            while (!token.IsCancellationRequested)
            {
                float wait = scanIntervalSeconds;
                try
                {
                    bool serverOk = await ScanOnce();
                    if (!serverOk)
                        wait = Mathf.Max(wait, 2f);   // back off while the server is down
                }
                catch (Exception ex)
                {
                    Debug.LogError("[FaceScanner] Scan failed: " + ex);
                    wait = 2f;
                }

                await Task.Delay(TimeSpan.FromSeconds(wait), token);
            }
        }
        catch (OperationCanceledException)
        {
            // object destroyed; stop quietly
        }
    }

    /// <summary>One scan. Returns false only if the server could not be reached.</summary>
    async Task<bool> ScanOnce()
    {
        byte[] jpg = null;

#if UNITY_EDITOR
        if (editorTestImage != null)
            jpg = editorTestImage.EncodeToJPG(jpegQuality);
#endif

        if (jpg == null)
        {
            if (passthrough == null)
            {
                SetText("No passthrough reference set");
                return true;
            }

            RenderTexture rt = await passthrough.GetFrameAsync(500);
            if (rt == null || rt.width == 0 || rt.height == 0)
            {
                SetText("Camera: " + passthrough.StatusMessage);
                return true;
            }
            jpg = EncodeFrame(rt);
        }

        var timer = System.Diagnostics.Stopwatch.StartNew();
        JarvisScanResponse resp = await FaceClient.RecognizeAsync(serverUrl, jpg);
        timer.Stop();
        if (resp == null)
        {
            SetText("Server unreachable");
            return false;
        }
        if (!string.IsNullOrEmpty(resp.error))
        {
            Debug.LogWarning("[FaceScanner] Server error: " + resp.error);
            SetText("Recognition error");
            return false;
        }

        RecordLatency(timer.ElapsedMilliseconds);
        Apply(resp);
        return true;
    }

    void RecordLatency(long ms)
    {
        lastMs = ms;
        totalMs += ms;
        scanCount++;
        Log($"Round trip {ms} ms (average {totalMs / (float)scanCount:F0} ms over {scanCount} scans)");
    }

    void Apply(JarvisScanResponse resp)
    {
        float now = Time.unscaledTime;
        var seenThisScan = new HashSet<string>();
        int unknown = 0;
        int total = resp.faces != null ? resp.faces.Length : 0;

        if (resp.faces != null)
        {
            foreach (var f in resp.faces)
            {
                if (f == null || f.box == null || f.box.Length < 4 || resp.width <= 0)
                    continue;

                float widthFraction = f.box[2] / (float)resp.width;
                if (widthFraction < minFaceWidthFraction)
                    continue;                              // too far away

                if (!f.known)
                {
                    unknown++;
                    continue;                              // not in the database: ignore
                }

                if (!seenThisScan.Add(f.name))
                    continue;                              // same person listed twice

                if (!seen.TryGetValue(f.name, out Seen s))
                {
                    s = new Seen();
                    seen[f.name] = s;
                }
                s.hits++;
                s.lastSeen = now;
                s.info = f.info;
                if (s.hits >= confirmScans)
                    s.confirmed = true;
            }
        }

        // Anyone not matched in this scan loses their streak, and is dropped once the hold time passes.
        var expired = new List<string>();
        foreach (var kv in seen)
        {
            if (seenThisScan.Contains(kv.Key))
                continue;
            kv.Value.hits = 0;
            if (now - kv.Value.lastSeen > holdSeconds)
                expired.Add(kv.Key);
        }
        foreach (var name in expired)
            seen.Remove(name);

        var sb = new StringBuilder();
        foreach (var kv in seen)
        {
            Seen s = kv.Value;
            if (!s.confirmed || now - s.lastSeen > holdSeconds)
                continue;

            sb.Append("<b>").Append(kv.Key).Append("</b>");
            if (!string.IsNullOrWhiteSpace(s.info))
                sb.Append('\n').Append(s.info);
            sb.Append("\n\n");
        }
        if (showUnknown && unknown > 0)
            sb.Append("Unknown x").Append(unknown);

        Log($"Scan: {total} face(s), {seenThisScan.Count} known in range, {unknown} unknown");
        string body = sb.Length > 0 ? sb.ToString().TrimEnd() : idleText;
        if (showLatency && scanCount > 0)
            body += $"\n\n<size=50%>{lastMs} ms  (avg {totalMs / (float)scanCount:F0} ms)</size>";
        SetText(body);
    }

    byte[] EncodeFrame(RenderTexture src)
    {
        int w = Mathf.Min(sendWidth, src.width);
        int h = Mathf.Max(1, Mathf.RoundToInt(src.height * (w / (float)src.width)));

        RenderTexture tmp = RenderTexture.GetTemporary(w, h, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        Graphics.Blit(src, tmp);

        RenderTexture prev = RenderTexture.active;
        RenderTexture.active = tmp;

        if (scratch == null || scratch.width != w || scratch.height != h)
        {
            if (scratch != null)
                Destroy(scratch);
            scratch = new Texture2D(w, h, TextureFormat.RGB24, false);
        }

        scratch.ReadPixels(new Rect(0, 0, w, h), 0, 0);
        scratch.Apply(false);

        RenderTexture.active = prev;
        RenderTexture.ReleaseTemporary(tmp);

        return scratch.EncodeToJPG(jpegQuality);
    }

    void SetText(string text)
    {
        if (outputText != null)
            outputText.text = text;
    }

    void OnDestroy()
    {
        if (scratch != null)
            Destroy(scratch);
    }
}