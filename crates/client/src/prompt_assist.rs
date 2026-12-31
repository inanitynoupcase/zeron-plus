use std::time::Duration;

use zeron_proto::prompt_assist::{
    PromptAssistContext, PromptAssistMode, VerifyError, parse_and_verify_gemini_response,
    prepare_gemini_request, segment_prompt,
};

use crate::error::{ClientError, Result};

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
const PRIMARY_MODEL: &str = "gemini-3.1-flash-lite";
const FALLBACK_MODEL: &str = "gemini-3.5-flash-lite";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(15);

pub async fn normalize_prompt(
    api_key: &str,
    raw: &str,
    mode: PromptAssistMode,
    ctx: &PromptAssistContext,
) -> Result<String> {
    let key = api_key.trim();
    if key.is_empty() {
        return Err(ClientError::Auth(
            "Gemini API key not configured. Add it in Settings -> Prompt & Voice.".into(),
        ));
    }
    let segmented = segment_prompt(raw);
    if segmented.has_unsegmentable_secret {
        return Err(ClientError::InvalidArgument(
            VerifyError::SecretBlocked.to_string(),
        ));
    }
    if !segmented.has_editable_content() {
        return Ok(raw.to_owned());
    }

    let key = key.to_owned();
    let raw = raw.to_owned();
    let ctx = ctx.clone();

    crate::runtime::run(async move {
        let mut last_err = None;
        for model in [PRIMARY_MODEL, FALLBACK_MODEL] {
            let prepared = prepare_gemini_request(model, mode, &raw, &ctx)
                .map_err(|e| ClientError::InvalidArgument(e.to_string()))?;
            match call_model(&key, model, &prepared.body).await {
                Ok(payload) => {
                    return parse_and_verify_gemini_response(&prepared, &payload)
                        .map_err(|e| ClientError::Internal(e.to_string()));
                }
                Err((true, err)) => {
                    last_err = Some(err);
                }
                Err((false, err)) => return Err(err),
            }
        }
        Err(last_err.unwrap_or_else(|| ClientError::Network("Gemini request failed".into())))
    })
    .await
}

async fn call_model(
    api_key: &str,
    model: &str,
    body: &serde_json::Value,
) -> std::result::Result<serde_json::Value, (bool, ClientError)> {
    let url = format!("{DEFAULT_BASE_URL}/models/{model}:generateContent");
    let response = tokio::time::timeout(
        REQUEST_TIMEOUT,
        crate::auth::http()
            .post(&url)
            .header("x-goog-api-key", api_key)
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .json(body)
            .send(),
    )
    .await
    .map_err(|_| {
        (
            true,
            ClientError::Network(format!("Gemini request timed out for {model}")),
        )
    })?
    .map_err(|e| {
        (
            true,
            ClientError::Network(redact_key(&format!("Gemini request failed: {e}"), api_key)),
        )
    })?;

    let status = response.status();
    if !status.is_success() {
        let text = tokio::time::timeout(REQUEST_TIMEOUT, response.text())
            .await
            .ok()
            .and_then(std::result::Result::ok)
            .unwrap_or_default();
        let snippet: String = text.trim().chars().take(240).collect();
        let msg = redact_key(
            &if snippet.is_empty() {
                format!("Gemini HTTP {} for {model}", status.as_u16())
            } else {
                format!("Gemini HTTP {} for {model}: {snippet}", status.as_u16())
            },
            api_key,
        );
        let retryable = matches!(status.as_u16(), 404 | 429 | 500 | 502 | 503 | 504);
        return Err((retryable, ClientError::Network(msg)));
    }

    tokio::time::timeout(REQUEST_TIMEOUT, response.json::<serde_json::Value>())
        .await
        .map_err(|_| {
            (
                true,
                ClientError::Network(format!("Gemini response timed out for {model}")),
            )
        })?
        .map_err(|e| {
            (
                true,
                ClientError::Network(redact_key(&format!("Gemini invalid JSON: {e}"), api_key)),
            )
        })
}

fn redact_key(msg: &str, key: &str) -> String {
    if !key.is_empty() && msg.contains(key) {
        msg.replace(key, "[REDACTED]")
    } else {
        msg.to_owned()
    }
}
