using UnityEngine;
using TMPro;

public class EmotionDetector : MonoBehaviour
{
    [SerializeField] private TMP_Text emotionText;
    [SerializeField] private TMP_Text helpfulText;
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
    [SerializeField] private float holdTime = 0.5f;    // seconds a new quadrant must persist

    [Header("Output (read-only)")]
    [SerializeField] Quadrant current;
    [SerializeField] float positiveEmotionPercentage;
    [SerializeField] public float negativeEmotionPercentage;
    [SerializeField] public float Arousal;


    public event System.Action<Quadrant> OnQuadrantChanged;

    Quadrant candidate = Quadrant.Neutral;
    float candidateTimer;

    void Update()
    {
        Arousal = converter.Arousal;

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

        emotionText.text = $"{current}";
        if (candidate == Quadrant.Neutral)
            helpfulText.text = "It's okay to simply exist in this moment. You don't always need to feel something extraordinary.";

        else if (candidate == Quadrant.Excited_Happy)
            helpfulText.text = "Let yourself enjoy this moment. Happiness doesn't have to last forever to be meaningful.";

        else if (candidate == Quadrant.Calm_Relaxed)
            helpfulText.text = "Take a breath. There's nowhere else you need to be, and nothing else you need to do right now.";

        else if (candidate == Quadrant.Angry_Tense)
            helpfulText.text = "Give yourself room to feel. You don't have to react to every emotion that comes your way.";

        else if (candidate == Quadrant.Sad_Tired)
            helpfulText.text = "It's okay to slow down. Even on your hardest days, you're still growing in ways you cannot see.";
                
    }

    Quadrant Detect(float v, float a)
    {
        if (new Vector2(v, a).magnitude < deadZone) return Quadrant.Neutral;

        if (v >= 0f) return a >= 0f ? Quadrant.Excited_Happy : Quadrant.Calm_Relaxed;
        return a >= 0f ? Quadrant.Angry_Tense : Quadrant.Sad_Tired;
    }
}