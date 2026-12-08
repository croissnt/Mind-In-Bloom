using UnityEngine;

public class EmotionDetector : MonoBehaviour
{
    public enum Quadrant
    {
        Neutral,
        Excited_Happy,   // +valence, +arousal
        Calm_Relaxed,    // +valence, -arousal
        Angry_Tense,     // -valence, +arousal
        Sad_Tired        // -valence, -arousal
    }

    [SerializeField] private Converter converter;

    [Header("Tuning")]
    [SerializeField] private float deadZone = 0.15f;   // inside this radius = Neutral
    [SerializeField] private float holdTime = 1.5f;    // seconds a new quadrant must persist

    [Header("Output (read-only)")]
    [SerializeField] private Quadrant current = Quadrant.Neutral;
    [SerializeField, Range(0f, 1f)] private float positiveEmotionPercentage;
    [SerializeField, Range(0f, 1f)] private float negativeEmotionPercentage;

    public Quadrant Current => current;
    public float PositiveEmotionPercentage => positiveEmotionPercentage;
    public float NegativeEmotionPercentage => negativeEmotionPercentage;

    public event System.Action<Quadrant> OnQuadrantChanged;

    Quadrant candidate = Quadrant.Neutral;
    float candidateTimer;

    void Update()
    {
        float v = converter.Valence;
        float a = converter.Arousal;

        // Updated every frame, before any early return
        positiveEmotionPercentage = Mathf.Clamp01((v + 1f) * 0.5f);
        negativeEmotionPercentage = 1f - positiveEmotionPercentage;

        Quadrant detected = Detect(v, a);

        // Still in the current quadrant: cancel any pending switch
        if (detected == current)
        {
            candidate = current;
            candidateTimer = 0f;
            return;
        }

        // A different quadrant than before: restart the timer
        if (detected != candidate)
        {
            candidate = detected;
            candidateTimer = 0f;
        }

        // Switch only after it has persisted for holdTime
        candidateTimer += Time.deltaTime;
        if (candidateTimer >= holdTime)
        {
            current = candidate;
            candidateTimer = 0f;
            Debug.Log($"EmotionDetector: quadrant={current}");
            OnQuadrantChanged?.Invoke(current);
        }
    }

    Quadrant Detect(float v, float a)
    {
        if (new Vector2(v, a).magnitude < deadZone) return Quadrant.Neutral;

        if (v >= 0f) return a >= 0f ? Quadrant.Excited_Happy : Quadrant.Calm_Relaxed;
        return a >= 0f ? Quadrant.Angry_Tense : Quadrant.Sad_Tired;
    }
}