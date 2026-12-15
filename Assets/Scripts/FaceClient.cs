using System;
using System.Threading.Tasks;
using UnityEngine;
using UnityEngine.Networking;

// These classes mirror the JSON that the backend's /recognize endpoint returns.
[Serializable]
public class JarvisFace
{
    public int[] box;          // [x, y, width, height] in image pixels, origin top-left
    public bool known;         // true if matched to someone in the database
    public string name;
    public string info;
    public float score;        // similarity to the best match (higher = more alike)
    public float detect_score; // how sure the detector is that this is a face
}

[Serializable]
public class JarvisScanResponse
{
    public int width;          // size of the image the backend analysed
    public int height;
    public JarvisFace[] faces;
    public string error;       // only present if the backend hit a problem
}

public static class FaceClient
{
    /// <summary>
    /// Sends one JPEG frame to {baseUrl}/recognize. Returns null if the server
    /// could not be reached or the reply could not be read.
    /// </summary>
    public static async Task<JarvisScanResponse> RecognizeAsync(string baseUrl, byte[] jpeg, int timeoutSeconds = 10)
    {
        if (jpeg == null || jpeg.Length == 0)
            return null;

        var form = new WWWForm();
        form.AddBinaryData("image", jpeg, "frame.jpg", "image/jpeg");

        using var request = UnityWebRequest.Post(baseUrl.TrimEnd('/') + "/recognize", form);
        request.timeout = timeoutSeconds;
        // ngrok's free plan can show a browser warning page; this header skips it.
        request.SetRequestHeader("ngrok-skip-browser-warning", "true");

        var op = request.SendWebRequest();
        while (!op.isDone)
            await Task.Yield();

        if (request.result != UnityWebRequest.Result.Success)
        {
            Debug.LogWarning("[FaceClient] /recognize failed: " + request.responseCode + " " + request.error);
            return null;
        }

        try
        {
            return JsonUtility.FromJson<JarvisScanResponse>(request.downloadHandler.text);
        }
        catch (Exception ex)
        {
            Debug.LogWarning("[FaceClient] Could not parse reply: " + ex.Message + " | " + request.downloadHandler.text);
            return null;
        }
    }
}
