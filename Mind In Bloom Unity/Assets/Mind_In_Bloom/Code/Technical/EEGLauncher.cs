using System.Collections;
using System.Diagnostics;
using UnityEngine;

public class EEGLauncher : MonoBehaviour
{
    // Full path to python.exe
    public string pythonPath = @"C:\Users\selin\AppData\Local\Programs\Python\Python313\python.exe";

    // The folder that directly contains main.py. Change this to your actual location.
    public string repoFolder = @"C:\Users\selin\IMDM_Classes\IMDM327\MindInBloom\Mind In Bloom\IMD-Lab-EEG-main\";

    public float delayBetween = 5f; // seconds to let main.py connect first

    Process mainProc, bandProc;

    IEnumerator Start()
    {
        mainProc = Launch("main.py");
        yield return new WaitForSeconds(delayBetween);
        bandProc = Launch("tools/band-OSC.py");        
    }

    Process Launch(string script)
    {
        var psi = new ProcessStartInfo
        {
            FileName = pythonPath,
            Arguments = script,
            WorkingDirectory = repoFolder,
            UseShellExecute = false,
            CreateNoWindow = true   // set to false if you want to see the terminal output
        };
        return Process.Start(psi);
    }

    void OnApplicationQuit()
    {
        Kill(bandProc);
        Kill(mainProc);
    }

    void Kill(Process p)
    {
        try { if (p != null && !p.HasExited) p.Kill(); } catch { }
    }
}