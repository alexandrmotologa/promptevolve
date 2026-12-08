package llm

import (
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/alexandrmotologa/promptevolve/pkg/cache"
)

// NewProvider builds a managed LLM Provider from explicit config and standard environment variables.
func NewProvider(cfg ProviderConfig, c *cache.Store, tracker *UsageTracker) (Provider, error) {
	kind := strings.ToLower(strings.TrimSpace(cfg.Kind))
	if kind == "" {
		kind = "openai"
	}
	timeout := time.Duration(cfg.TimeoutSec) * time.Second
	if timeout <= 0 {
		timeout = 60 * time.Second
	}
	retries := cfg.MaxRetries
	if retries == 0 {
		retries = 3
	}

	var base Provider
	switch kind {
	case "openai":
		key := firstNonEmpty(cfg.APIKey, os.Getenv("OPENAI_API_KEY"))
		url := firstNonEmpty(cfg.BaseURL, os.Getenv("OPENAI_BASE_URL"), "https://api.openai.com/v1")
		model := firstNonEmpty(cfg.Model, "gpt-4o-mini")
		if key == "" && strings.HasPrefix(url, "https://api.openai.com") {
			return nil, fmt.Errorf("missing OPENAI_API_KEY for openai provider")
		}
		base = NewOpenAICompatible("openai", url, key, model, timeout)

	case "groq":
		key := firstNonEmpty(cfg.APIKey, os.Getenv("GROQ_API_KEY"))
		url := firstNonEmpty(cfg.BaseURL, "https://api.groq.com/openai/v1")
		model := firstNonEmpty(cfg.Model, "llama-3.3-70b-versatile")
		if key == "" {
			return nil, fmt.Errorf("missing GROQ_API_KEY for groq provider")
		}
		base = NewOpenAICompatible("groq", url, key, model, timeout)

	case "openrouter":
		key := firstNonEmpty(cfg.APIKey, os.Getenv("OPENROUTER_API_KEY"))
		url := firstNonEmpty(cfg.BaseURL, "https://openrouter.ai/api/v1")
		model := firstNonEmpty(cfg.Model, "openai/gpt-4o-mini")
		if key == "" {
			return nil, fmt.Errorf("missing OPENROUTER_API_KEY for openrouter provider")
		}
		base = NewOpenAICompatible("openrouter", url, key, model, timeout)

	case "ollama":
		url := firstNonEmpty(cfg.BaseURL, os.Getenv("OLLAMA_HOST"), "http://localhost:11434/v1")
		if !strings.HasSuffix(strings.TrimRight(url, "/"), "/v1") {
			url = strings.TrimRight(url, "/") + "/v1"
		}
		model := firstNonEmpty(cfg.Model, "llama3.2")
		base = NewOpenAICompatible("ollama", url, cfg.APIKey, model, timeout)

	case "custom", "openai-compatible":
		if cfg.BaseURL == "" {
			return nil, fmt.Errorf("--base-url is required for custom provider")
		}
		key := firstNonEmpty(cfg.APIKey, os.Getenv("OPENAI_API_KEY"))
		model := firstNonEmpty(cfg.Model, "default")
		base = NewOpenAICompatible("custom", cfg.BaseURL, key, model, timeout)

	case "anthropic":
		key := firstNonEmpty(cfg.APIKey, os.Getenv("ANTHROPIC_API_KEY"))
		if key == "" {
			return nil, fmt.Errorf("missing ANTHROPIC_API_KEY for anthropic provider")
		}
		model := firstNonEmpty(cfg.Model, "claude-3-5-haiku-latest")
		base = NewAnthropic(cfg.BaseURL, key, model, timeout)

	case "gemini":
		key := firstNonEmpty(cfg.APIKey, os.Getenv("GEMINI_API_KEY"), os.Getenv("GOOGLE_API_KEY"))
		if key == "" {
			return nil, fmt.Errorf("missing GEMINI_API_KEY for gemini provider")
		}
		model := firstNonEmpty(cfg.Model, "gemini-2.5-flash")
		base = NewGemini(cfg.BaseURL, key, model, timeout)

	default:
		return nil, fmt.Errorf("unsupported provider %q (supported: openai, anthropic, gemini, groq, openrouter, ollama, custom)", kind)
	}

	return NewManagedProvider(base, c, tracker, cfg.RateLimit, retries), nil
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}
