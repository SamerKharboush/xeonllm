// XeonLLM - run LLMs (fork of ToshLLM) locally on Intel Macs with AMD GPUs
// Copyright (C) 2026 Engelbert Delgado <engeldlgado@gmail.com>
// SPDX-License-Identifier: GPL-3.0-or-later

//! Settings key names, identical to the 0.2.x `SettingsKeys` (Sources/App/Support.swift), so a 0.2.x
//! settings archive or preferences domain reads back unchanged. Generated from the Swift source; do not edit by hand.

pub const AGENT_TOOLS_ENABLED: &str = "agentToolsEnabled";
pub const API_KEY_ENABLED: &str = "apiKeyEnabled";
pub const APP_ACCENT: &str = "appAccent";
pub const AUDIO_EXPORT_FORMAT: &str = "audioExportFormat";
pub const AUDIO_EXPORT_TRACK: &str = "audioExportTrack";
pub const AUDIO_FOLLOW_TRANSCRIPT: &str = "audioFollowTranscript";
pub const AUDIO_GLOSSARY: &str = "audioGlossary";
pub const AUDIO_LANGUAGE: &str = "audioLanguage";
pub const AUDIO_OPERATION: &str = "audioOperation";
pub const AUDIO_TARGET_LANGUAGE: &str = "audioTargetLanguage";
pub const AUDIO_TRANSCRIPT_MODE: &str = "audioTranscriptMode";
pub const AUDIO_TRANSLATION_MODEL: &str = "audioTranslationModel";
pub const AUDIO_VADMAX_SPEECH_SECONDS: &str = "audioVADMaxSpeechSeconds";
pub const AUDIO_VADMIN_SILENCE_MS: &str = "audioVADMinSilenceMS";
pub const AUDIO_VADMIN_SPEECH_MS: &str = "audioVADMinSpeechMS";
pub const AUDIO_VADMODE: &str = "audioVADMode";
pub const AUDIO_VADPROFILE: &str = "audioVADProfile";
pub const AUDIO_VADSPEECH_PAD_MS: &str = "audioVADSpeechPadMS";
pub const AUDIO_VADTHRESHOLD: &str = "audioVADThreshold";
pub const AUTO_KVMODE: &str = "autoKVMode";
pub const AUTO_START: &str = "autoStart";
pub const BENCH_ADVANCED: &str = "benchAdvanced";
pub const BENCH_DEPTH: &str = "benchDepth";
pub const BENCH_PP: &str = "benchPP";
pub const BENCH_TG: &str = "benchTG";
pub const BENCHMARK_INSTALLATION_ID: &str = "benchmarkInstallationId";
pub const BENCHMARK_KEY_FINGERPRINT: &str = "benchmarkKeyFingerprint";
pub const CACHE_RAM: &str = "cacheRAM";
pub const CACHE_REUSE: &str = "cacheReuse";
pub const CACHE_TYPE_K: &str = "cacheTypeK";
pub const CACHE_TYPE_V: &str = "cacheTypeV";
pub const CARD_HEALTH_FORCE_INCLUDE: &str = "cardHealthForceInclude";
pub const CHAT_AGENTIC_MAX_TURNS: &str = "chatAgenticMaxTurns";
pub const CHAT_AUTO_COMPACT: &str = "chatAutoCompact";
pub const CHAT_BACKEND_SAMPLING: &str = "chatBackendSampling";
pub const CHAT_CUSTOM_JSON: &str = "chatCustomJSON";
pub const CHAT_DRY_ALLOWED_LENGTH: &str = "chatDryAllowedLength";
pub const CHAT_DRY_BASE: &str = "chatDryBase";
pub const CHAT_DRY_MULTIPLIER: &str = "chatDryMultiplier";
pub const CHAT_DRY_PENALTY_LAST_N: &str = "chatDryPenaltyLastN";
pub const CHAT_DYNATEMP_EXPONENT: &str = "chatDynatempExponent";
pub const CHAT_DYNATEMP_RANGE: &str = "chatDynatempRange";
pub const CHAT_FONT_SCALE: &str = "chatFontScale";
pub const CHAT_FREQUENCY_PENALTY: &str = "chatFrequencyPenalty";
pub const CHAT_MAP_TOOL_ENABLED: &str = "chatMapToolEnabled";
pub const CHAT_MAX_IMAGE_MEGAPIXELS: &str = "chatMaxImageMegapixels";
pub const CHAT_MAX_TOKENS: &str = "chatMaxTokens";
pub const CHAT_MIN_P: &str = "chatMinP";
pub const CHAT_PDFAS_IMAGES: &str = "chatPDFAsImages";
pub const CHAT_PASTE_LONG_TEXT_LENGTH: &str = "chatPasteLongTextLength";
pub const CHAT_PRESENCE_PENALTY: &str = "chatPresencePenalty";
pub const CHAT_REASONING_EFFORT: &str = "chatReasoningEffort";
pub const CHAT_REPEAT_LAST_N: &str = "chatRepeatLastN";
pub const CHAT_REPEAT_PENALTY: &str = "chatRepeatPenalty";
pub const CHAT_ROAD_ROUTE_ENABLED: &str = "chatRoadRouteEnabled";
pub const CHAT_SAMPLERS: &str = "chatSamplers";
pub const CHAT_SEED: &str = "chatSeed";
pub const CHAT_SELECTED_MODEL: &str = "chatSelectedModel";
pub const CHAT_SHOW_SYSTEM_MESSAGE: &str = "chatShowSystemMessage";
pub const CHAT_SORT_ORDER: &str = "chatSortOrder";
pub const CHAT_SYSTEM: &str = "chatSystem";
pub const CHAT_TEMP: &str = "chatTemp";
pub const CHAT_THINKING: &str = "chatThinking";
pub const CHAT_TOP_K: &str = "chatTopK";
pub const CHAT_TOP_P: &str = "chatTopP";
pub const CHAT_TYPICAL_P: &str = "chatTypicalP";
pub const CHAT_WIDTH: &str = "chatWidth";
pub const CHAT_XTCPROBABILITY: &str = "chatXTCProbability";
pub const CHAT_XTCTHRESHOLD: &str = "chatXTCThreshold";
pub const CONTEXT_AUTOMATIC: &str = "contextAutomatic";
pub const CONTEXT_DRAFT_MODELS: &str = "contextDraftModels";
pub const CTX: &str = "ctx";
pub const DFLASH_DISABLED: &str = "dflashDisabled";
pub const DFLASH_MODES: &str = "dflashModes";
pub const DFLASH_WARNING_ACKNOWLEDGED: &str = "dflashWarningAcknowledged";
pub const DYNAMIC_MOE_ENABLED: &str = "dynamicMoeEnabled";
pub const DYNAMIC_MOE_LEAN_RAM: &str = "dynamicMoeLeanRAM";
pub const EMBEDDINGS: &str = "embeddings";
pub const ENGINE_KIND: &str = "engineKind";
pub const EXECUTION_MODE: &str = "executionMode";
pub const EXTENSIONS_FOLDER: &str = "extensionsFolder";
pub const EXTRA_ARGS: &str = "extraArgs";
pub const EXTRA_ARGS_BY_MODEL: &str = "extraArgsByModel";
pub const FA_AMD: &str = "faAmd";
pub const FLASH_ATTN: &str = "flashAttn";
pub const FORCE_PRIVATE_BUFFERS: &str = "forcePrivateBuffers";
pub const GPU_INDEX: &str = "gpuIndex";
pub const GPU_LIST: &str = "gpuList";
pub const GPUS_CARD_COLLAPSED: &str = "gpusCardCollapsed";
pub const HUB_ENDPOINT: &str = "hubEndpoint";
pub const HUB_ENDPOINT_CUSTOM: &str = "hubEndpointCustom";
pub const IMAGE_MAX_TOKENS: &str = "imageMaxTokens";
pub const IMAGE_STUDIO_MODE: &str = "imageStudioMode";
pub const IMAGEN_ASPECT: &str = "imagenAspect";
pub const IMAGEN_BASE_SIZE: &str = "imagenBaseSize";
pub const IMAGEN_CANVAS_GRID: &str = "imagenCanvasGrid";
pub const IMAGEN_CLEANUP_ON_CLOSE: &str = "imagenCleanupOnClose";
pub const IMAGEN_CUSTOM_CFG: &str = "imagenCustomCfg";
pub const IMAGEN_CUSTOM_IS_DIFFUSION: &str = "imagenCustomIsDiffusion";
pub const IMAGEN_CUSTOM_MODEL: &str = "imagenCustomModel";
pub const IMAGEN_CUSTOM_TEXT_ENCODER: &str = "imagenCustomTextEncoder";
pub const IMAGEN_CUSTOM_VAE: &str = "imagenCustomVAE";
pub const IMAGEN_FORMAT: &str = "imagenFormat";
pub const IMAGEN_GPU: &str = "imagenGPU";
pub const IMAGEN_INIT_IMAGE: &str = "imagenInitImage";
pub const IMAGEN_INSTANCES: &str = "imagenInstances";
pub const IMAGEN_MODEL: &str = "imagenModel";
pub const IMAGEN_OFFLOAD_CPU: &str = "imagenOffloadCPU";
pub const IMAGEN_PROMPT: &str = "imagenPrompt";
pub const IMAGEN_QUEUE_GRID: &str = "imagenQueueGrid";
pub const IMAGEN_SEED: &str = "imagenSeed";
pub const IMAGEN_STEPS: &str = "imagenSteps";
pub const IMAGEN_STRENGTH: &str = "imagenStrength";
pub const INCOMPATIBLE_MMPROJ: &str = "incompatibleMmproj";
pub const JINJA: &str = "jinja";
pub const JS_SANDBOX_ENABLED: &str = "jsSandboxEnabled";
pub const LOAD_VISION: &str = "loadVision";
pub const LOCAL_NETWORK_DISCOVERY: &str = "localNetworkDiscovery";
pub const MAP_FOLDER: &str = "mapFolder";
pub const MAP_STYLE: &str = "mapStyle";
pub const MATH_AGENT_ENABLED: &str = "mathAgentEnabled";
pub const MATH_TOOLS_ALLOWED: &str = "mathToolsAllowed";
pub const MCP_SERVERS: &str = "mcpServers";
pub const MEMORY_ARCHIVE_HOOK_SECRET: &str = "memoryArchiveHookSecret";
pub const MEMORY_ARCHIVE_HOOK_URL: &str = "memoryArchiveHookURL";
pub const MEMORY_TOOLS_ENABLED: &str = "memoryToolsEnabled";
pub const MENU_BAR_GPU: &str = "menuBarGPU";
pub const MENU_BAR_ICON: &str = "menuBarIcon";
pub const MGPU_EVENTS: &str = "mgpuEvents";
pub const MGPU_PEER: &str = "mgpuPeer";
pub const MLOCK: &str = "mlock";
pub const MMPROJ_OVERRIDE: &str = "mmprojOverride";
pub const MODEL_DIGEST: &str = "modelDigest";
pub const MODEL_PATH: &str = "modelPath";
pub const MODEL_SOURCE: &str = "modelSource";
pub const MODELS_DIR: &str = "modelsDir";
pub const MTP_DISABLED_MODELS: &str = "mtpDisabledModels";
pub const MULTI_GPU: &str = "multiGPU";
pub const MULTI_GPUCOUNT: &str = "multiGPUCount";
pub const NCMOE: &str = "ncmoe";
pub const NCMOE_BY_MODEL: &str = "ncmoeByModel";
pub const NGL: &str = "ngl";
pub const NO_MMAP: &str = "noMmap";
pub const ONBOARDING_DONE: &str = "onboardingDone";
pub const PARALLEL_SLOTS: &str = "parallelSlots";
pub const PERSIST_CACHE: &str = "persistCache";
pub const PORT: &str = "port";
pub const PREFETCH_CLIFF_BY_MODEL: &str = "prefetchCliffByModel";
pub const PREFETCH_EXPERTS: &str = "prefetchExperts";
pub const REASONING_INLINE: &str = "reasoningInline";
pub const REPEATABLE_ANSWERS_MODELS: &str = "repeatableAnswersModels";
pub const ROUTER_MODE: &str = "routerMode";
pub const ROUTER_MODELS_MAX: &str = "routerModelsMax";
pub const SCIENTIFIC_ENABLED: &str = "scientificEnabled";
pub const SEPARATE_KV: &str = "separateKV";
pub const SERVER_BINARY: &str = "serverBinary";
pub const SERVER_CONFIGURATION_ADVANCED: &str = "serverConfigurationAdvanced";
pub const SERVER_DEFAULT_MAX_TOKENS: &str = "serverDefaultMaxTokens";
pub const SERVER_DEFAULT_REASONING: &str = "serverDefaultReasoning";
pub const SMOOTH_TYPING: &str = "smoothTyping";
pub const SPEC_MTP: &str = "specMTP";
pub const SPEECH_INPUT_METHOD: &str = "speechInputMethod";
pub const SPLIT_GROUP_SIZE: &str = "splitGroupSize";
pub const SPLIT_MODE: &str = "splitMode";
pub const SUBTITLE_STYLE: &str = "subtitleStyle";
pub const SYMPY_ENABLED: &str = "sympyEnabled";
pub const THREADS: &str = "threads";
pub const TOOL_RESULT_LIMIT: &str = "toolResultLimit";
pub const TOOLS_RUNTIME: &str = "toolsRuntime";
pub const TOOLS_UNSUPPORTED_MODELS: &str = "toolsUnsupportedModels";
pub const UBATCH: &str = "ubatch";
pub const UI_MCP_PROXY: &str = "uiMcpProxy";
pub const UPDATE_AUTO_CHECK: &str = "updateAutoCheck";
pub const UPDATE_LAST_CHECK: &str = "updateLastCheck";
pub const UPSCALER_CUSTOM_MODEL: &str = "upscalerCustomModel";
pub const UPSCALER_FLAVOR: &str = "upscalerFlavor";
pub const UPSCALER_SCALE: &str = "upscalerScale";
pub const VIDEO_FRAMES: &str = "videoFrames";
pub const VIDEO_GPU: &str = "videoGPU";
pub const VIDEO_MODEL: &str = "videoModel";
pub const VIDEO_NEGATIVE_PROMPT: &str = "videoNegativePrompt";
pub const VIDEO_NEGATIVE_SEEDED: &str = "videoNegativeSeeded";
pub const VIDEO_RECIPE_VERSION: &str = "videoRecipeVersion";
pub const VIDEO_SIZE: &str = "videoSize";
pub const VIDEO_STEPS: &str = "videoSteps";
pub const VIDEO_VAETILING: &str = "videoVAETiling";
pub const VRAM_RESERVE: &str = "vramReserve";
pub const WHISPER_LOAD_POLICY: &str = "whisperLoadPolicy";
pub const WHISPER_MODEL: &str = "whisperModel";

/// Every tunable option: what "reset to defaults" clears and what a settings archive carries, in 0.2.x order.
pub const RESETTABLE_OPTION_KEYS: &[&str] = &[
    SERVER_BINARY,
    PORT,
    NGL,
    NCMOE,
    CTX,
    CONTEXT_AUTOMATIC,
    THREADS,
    FLASH_ATTN,
    NO_MMAP,
    JINJA,
    VRAM_RESERVE,
    GPU_INDEX,
    GPU_LIST,
    WHISPER_MODEL,
    SPEECH_INPUT_METHOD,
    WHISPER_LOAD_POLICY,
    AUDIO_OPERATION,
    AUDIO_LANGUAGE,
    AUDIO_TARGET_LANGUAGE,
    AUDIO_EXPORT_FORMAT,
    AUDIO_FOLLOW_TRANSCRIPT,
    AUDIO_TRANSCRIPT_MODE,
    AUDIO_EXPORT_TRACK,
    AUDIO_GLOSSARY,
    AUDIO_TRANSLATION_MODEL,
    AUDIO_VADMODE,
    AUDIO_VADPROFILE,
    AUDIO_VADTHRESHOLD,
    AUDIO_VADMIN_SPEECH_MS,
    AUDIO_VADMIN_SILENCE_MS,
    AUDIO_VADMAX_SPEECH_SECONDS,
    AUDIO_VADSPEECH_PAD_MS,
    EXTRA_ARGS,
    EMBEDDINGS,
    AGENT_TOOLS_ENABLED,
    TOOLS_RUNTIME,
    JS_SANDBOX_ENABLED,
    SYMPY_ENABLED,
    SCIENTIFIC_ENABLED,
    MATH_AGENT_ENABLED,
    MATH_TOOLS_ALLOWED,
    TOOL_RESULT_LIMIT,
    MEMORY_TOOLS_ENABLED,
    CHAT_MAP_TOOL_ENABLED,
    CHAT_ROAD_ROUTE_ENABLED,
    MAP_STYLE,
    MAP_FOLDER,
    TOOLS_UNSUPPORTED_MODELS,
    MCP_SERVERS,
    UI_MCP_PROXY,
    CACHE_TYPE_K,
    CACHE_TYPE_V,
    MLOCK,
    CACHE_RAM,
    PARALLEL_SLOTS,
    SEPARATE_KV,
    REASONING_INLINE,
    SERVER_DEFAULT_REASONING,
    SERVER_DEFAULT_MAX_TOKENS,
    SPEC_MTP,
    MTP_DISABLED_MODELS,
    CONTEXT_DRAFT_MODELS,
    REPEATABLE_ANSWERS_MODELS,
    FA_AMD,
    PREFETCH_EXPERTS,
    UBATCH,
    DYNAMIC_MOE_ENABLED,
    DYNAMIC_MOE_LEAN_RAM,
    ROUTER_MODE,
    ROUTER_MODELS_MAX,
    PERSIST_CACHE,
    MULTI_GPU,
    MULTI_GPUCOUNT,
    SPLIT_MODE,
    SPLIT_GROUP_SIZE,
    MGPU_EVENTS,
    MGPU_PEER,
    FORCE_PRIVATE_BUFFERS,
    CACHE_REUSE,
    API_KEY_ENABLED,
    LOCAL_NETWORK_DISCOVERY,
    MENU_BAR_ICON,
    MENU_BAR_GPU,
    AUTO_START,
    UPDATE_AUTO_CHECK,
    APP_ACCENT,
    CHAT_TEMP,
    CHAT_MAX_TOKENS,
    CHAT_SYSTEM,
    CHAT_THINKING,
    CHAT_REASONING_EFFORT,
    CHAT_TOP_P,
    CHAT_MIN_P,
    CHAT_TOP_K,
    CHAT_REPEAT_PENALTY,
    CHAT_REPEAT_LAST_N,
    CHAT_SEED,
    CHAT_DYNATEMP_RANGE,
    CHAT_DYNATEMP_EXPONENT,
    CHAT_XTCPROBABILITY,
    CHAT_XTCTHRESHOLD,
    CHAT_TYPICAL_P,
    CHAT_PRESENCE_PENALTY,
    CHAT_FREQUENCY_PENALTY,
    CHAT_DRY_MULTIPLIER,
    CHAT_DRY_BASE,
    CHAT_DRY_ALLOWED_LENGTH,
    CHAT_DRY_PENALTY_LAST_N,
    CHAT_SAMPLERS,
    CHAT_BACKEND_SAMPLING,
    CHAT_CUSTOM_JSON,
    CHAT_AGENTIC_MAX_TURNS,
    CHAT_PASTE_LONG_TEXT_LENGTH,
    CHAT_MAX_IMAGE_MEGAPIXELS,
    CHAT_PDFAS_IMAGES,
    CHAT_AUTO_COMPACT,
    CHAT_SHOW_SYSTEM_MESSAGE,
    SMOOTH_TYPING,
    IMAGEN_ASPECT,
    IMAGEN_BASE_SIZE,
    IMAGEN_STEPS,
    IMAGEN_FORMAT,
    IMAGEN_OFFLOAD_CPU,
    IMAGEN_GPU,
];
