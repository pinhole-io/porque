//! superglue-backed LLM completion for turns.

use superglue::chat::{complete_with_tools, ChatOptions, CompletionOutcome};
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::{ClientConfig, HttpClient};
use superglue::openai::ChatMessage;
use superglue::tools::ToolRegistry;

use crate::config::JarvisConfig;
use crate::JarvisError;

pub struct LlmClient {
    http: HttpClient,
    tools: ToolRegistry,
    hooks: HookRegistry,
    guardrails: GuardrailRegistry,
    options: ChatOptions,
}

impl LlmClient {
    pub fn from_config(config: &JarvisConfig) -> Result<Self, JarvisError> {
        let api_key = config
            .openai_api_key
            .clone()
            .ok_or(JarvisError::TurnsDisabled)?;
        let http = HttpClient::new(ClientConfig::default())
            .map_err(|e| JarvisError::Llm(e.to_string()))?;

        let options =
            ChatOptions::new(&config.openai_base_url, api_key, &config.openai_model);

        Ok(Self {
            http,
            tools: ToolRegistry::new(),
            hooks: HookRegistry::new(),
            guardrails: GuardrailRegistry::new(),
            options,
        })
    }

    pub async fn complete_turn(
        &self,
        system_prompt: &str,
        history: &[ChatMessage],
        user_input: &str,
    ) -> Result<CompletionOutcome, JarvisError> {
        let mut messages = history.to_vec();
        messages.push(ChatMessage::text("user", user_input));
        let mut opts = self.options.clone();
        opts.system_prompt = Some(system_prompt.to_string());
        complete_with_tools(
            &self.http,
            &self.tools,
            &self.hooks,
            &self.guardrails,
            messages,
            &opts,
        )
        .await
        .map_err(|e| JarvisError::Llm(e.to_string()))
    }
}
