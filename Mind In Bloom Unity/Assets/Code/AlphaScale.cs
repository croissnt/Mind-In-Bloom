using UnityEngine;

public class AlphaScale : MonoBehaviour
{
    public GameObject eeg;
    public float smoothing = 3f;
    float current = 1f;

    void Update()
    {
        float target = Mathf.Clamp(eeg.GetComponent<EEGReceiver>().Alpha / 2f, 0.5f, 3f);
        current = Mathf.Lerp(current, target, Time.deltaTime * smoothing);
        transform.localScale = Vector3.one * current;
    }
}
