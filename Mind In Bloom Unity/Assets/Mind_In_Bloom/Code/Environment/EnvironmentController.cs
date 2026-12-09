
using UnityEngine;

public class EnvironmentController : MonoBehaviour
{
    [Header("Materials")]
    public Material leafMat;
    public Material bushMat;

    [Header("Emotion Settings")]
    [Range(0f, 1f)]
    public float negativeThreshold = 0.25f;

    [Range(0f, 1f)]
    public float fullFadeAt = 0.75f;

    public bool percentageIsZeroTo100 = false;

    [Header("Fade Settings")]
    [Range(0f, 1f)]
    public float minAlpha = 0f;

    [Header("Transition Speeds")]
    [Tooltip("How quickly the environment fades")]
    public float fadeSpeed = 1.5f;

    [Tooltip("How slowly the environment regenerates")]
    public float recoverySpeed = 0.3f;

    [Header("Particle System")]
    public ParticleSystem environmentParticles;

    [Tooltip("Original particles emitted per second")]
    public float originalEmissionRate = 20f;

    [Header("Emotion Detector")]
    public EmotionDetector emotionGraph;

    private float currentFade = 0f;

    private static readonly int FadeId =
        Shader.PropertyToID("_Fade");

    private static readonly int BaseColorId =
        Shader.PropertyToID("_BaseColor");


    void Start()
    {
        if (emotionGraph == null)
        {
            emotionGraph = FindAnyObjectByType<EmotionDetector>();
        }

        if (emotionGraph == null)
        {
            Debug.LogError("EnvironmentController: EmotionDetector not found!");
            enabled = false;
            return;
        }

        if (environmentParticles != null)
        {
            var emission = environmentParticles.emission;
            originalEmissionRate = emission.rateOverTimeMultiplier;
        }

        currentFade = 0f;

        ApplyFade(currentFade);
        UpdateParticles(currentFade);

        Debug.Log("EnvironmentController connected!");
    }


    void Update()
    {
        if (emotionGraph == null)
            return;

        // Get negative emotion
        float negative = emotionGraph.negativeEmotionPercentage;

        if (percentageIsZeroTo100)
            negative /= 100f;

        negative = Mathf.Clamp01(negative);

        // Calculate target fade
        float targetFade = Mathf.InverseLerp(
            negativeThreshold,
            fullFadeAt,
            negative
        );

        // Faster fading, slower recovery
        float speed = targetFade > currentFade
            ? fadeSpeed
            : recoverySpeed;

        currentFade = Mathf.MoveTowards(
            currentFade,
            targetFade,
            speed * Time.deltaTime
        );

        ApplyFade(currentFade);
        UpdateParticles(currentFade);
    }


    void ApplyFade(float fade)
    {
        float alpha = Mathf.Lerp(1f, minAlpha, fade);

        SetAlpha(leafMat, alpha);
        SetAlpha(bushMat, alpha);
    }


    void UpdateParticles(float fade)
    {
        if (environmentParticles == null)
            return;

        // Store emission module before modifying it
        var emission = environmentParticles.emission;

        // Reduce particle emission as environment fades
        emission.rateOverTimeMultiplier =
            originalEmissionRate * (1f - fade);
    }


    void SetAlpha(Material mat, float alpha)
    {
        if (mat == null)
            return;

        if (mat.HasProperty(FadeId))
        {
            mat.SetFloat(FadeId, alpha);
        }
        else if (mat.HasProperty(BaseColorId))
        {
            Color color = mat.GetColor(BaseColorId);
            color.a = alpha;
            mat.SetColor(BaseColorId, color);
        }
        else
        {
            Debug.LogWarning(
                mat.name + " does not have a supported fade property!"
            );
        }
    }


    void OnDisable()
    {
        SetAlpha(leafMat, 1f);
        SetAlpha(bushMat, 1f);

        if (environmentParticles != null)
        {
            var emission = environmentParticles.emission;
            emission.rateOverTimeMultiplier = originalEmissionRate;
        }
    }


    void OnValidate()
    {
        fullFadeAt = Mathf.Max(
            fullFadeAt,
            negativeThreshold + 0.001f
        );

        fadeSpeed = Mathf.Max(0f, fadeSpeed);
        recoverySpeed = Mathf.Max(0f, recoverySpeed);
    }
}
