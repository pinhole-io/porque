//! superglue-backed LLM completion for turns.

pub mod system_one;

pub use system_one::{
    clip_state, SystemOneClient, CHOICE_MIN_CONFIDENCE, NOUL_YES, SYSTEM_ONE_TIMEOUT,
};

use superglue::chat::{complete_with_tools, ChatOptions, CompletionOutcome};
use superglue::guardrails::GuardrailRegistry;
use superglue::hooks::HookRegistry;
use superglue::http::{ClientConfig, HttpClient};
use superglue::openai::ChatMessage;
use superglue::tools::ToolRegistry;

use crate::config::PorqueConfig;
use crate::PorqueError;

pub struct LlmClient {
    http: HttpClient,
    tools: ToolRegistry,
    hooks: HookRegistry,
    guardrails: GuardrailRegistry,
    options: ChatOptions,
}

impl LlmClient {
    pub fn from_config(config: &PorqueConfig) -> Result<Self, PorqueError> {
        let api_key = config
            .openai_api_key
            .clone()
            .ok_or(PorqueError::TurnsDisabled)?;
        let http = HttpClient::new(ClientConfig::default())
            .map_err(|e| PorqueError::Llm(e.to_string()))?;

        let options = ChatOptions::new(&config.openai_base_url, api_key, &config.openai_model);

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
    ) -> Result<CompletionOutcome, PorqueError> {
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
        .map_err(|e| PorqueError::Llm(e.to_string()))
    }
}
