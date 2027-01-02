export type RoleName = "TOP" | "JUNGLE" | "MIDDLE" | "BOTTOM" | "UTILITY";
export type GameModeType = "draft" | "aram" | "aram_mayhem";

export interface DraftSlot {
  cell_id: number;
  display_label: string;
  is_self: boolean;
  assigned_role: string;
  inferred_role?: string;
  inferred_role_reason?: string;
  champion_id: number;
  champion_name: string;
  champion_key: string;
  icon_url: string;
  intent_champion_id?: number;
  intent_champion_name: string;
  banned_champion_id?: number;
  banned_champion_name?: string;
  is_acting_now: boolean;
  action_type: string;
  locked_in: boolean;
}

export interface BanEntry {
  champion_id: number;
  champion_name: string;
  champion_key: string;
  icon_url: string;
  actor_cell_id?: number;
}

export interface BenchChampion {
  champion_id: number;
  champion_name: string;
  champion_key: string;
  icon_url: string;
}

export interface TeamCompSummary {
  ad_count: number;
  ap_count: number;
  pure_ad_count?: number;
  pure_ap_count?: number;
  mixed_count?: number;
  tank_count: number;
  engage_count: number;
  peel_count: number;
  dive_count: number;
  assassin_count: number;
  poke_count: number;
  hard_cc_count?: number;
  healing_count?: number;
  shield_count?: number;
  splitpush_count?: number;
  waveclear_count?: number;
  enchanter_count?: number;
  hypercarry_count?: number;
  early_count?: number;
  scaling_count?: number;
  auto_attacker_count?: number;
  ap_carry_weight?: number;
  ad_carry_weight?: number;
  melee_count?: number;
  range_count?: number;
  comp_archetype?: string;
  picked_count: number;
  needed_damage_type: string;
  damage_skew_severity?: string;
  needs_engage: boolean;
  needs_cc?: boolean;
  threat_tags: string[];
  gap_summary: string;
}

export interface TeamCompScore {
  score: number;
  grade: string;
  win_rate_score: number;
  matchup_score: number;
  synergy_score: number;
  structure_score: number;
  avg_meta_wr: number;
  archetype: string;
  highlights: string[];
  warnings: string[];
}

export interface CompScorecard {
  my_team: TeamCompScore;
  enemy_team: TeamCompScore;
  edge_score: number;
  verdict: string;
  personal_delta: number;
  personal_champion: string;
  personal_note: string;
  key_matchup_note: string;
  generated_at: number;
}

export interface DraftState {
  source: "lcu" | "simulator" | "idle";
  lcu_connected: boolean;
  gameflow_phase: string;
  game_mode?: GameModeType;
  queue_id?: number;
  phase: string;
  my_side: "blue" | "red";
  local_cell_id: number;
  local_role: string;
  is_my_turn: boolean;
  turn_action_type: "ban" | "pick" | null;
  turn_action_id: number | null;
  time_left_ms: number;
  my_pick_position?: number;
  enemies_remaining_to_pick?: number;
  allies_remaining_to_pick?: number;
  my_team: DraftSlot[];
  their_team: DraftSlot[];
  my_bans: BanEntry[];
  their_bans: BanEntry[];
  bench_enabled?: boolean;
  bench_champions?: BenchChampion[];
  rerolls_remaining?: number;
  team_comp: TeamCompSummary;
  enemy_comp: TeamCompSummary;
  comp_scorecard?: CompScorecard | null;
  anonymized: boolean;
  draft_fingerprint: string;
  scenario_name: string;
}

export interface AramAugmentRecommendation {
  id: number;
  name: string;
  rarity?: string;
  tier: number;
  grade: string;
  description: string;
}

export interface ChampionRecommendation {
  rank: number;
  champion_name: string;
  champion_key: string;
  icon_url: string;
  tag: string;
  pool_status?: string;
  damage_type?: string;
  signal_badges?: string[];
  confidence_score: number;
  meta_win_rate: number;
  win_rate_rank: number;
  opgg_tier: number;
  matchup_delta: number;
  personal_win_rate: number | null;
  personal_games: number;
  mastery_points: number;
  rationale: string;
  synergy_notes: string[];
  counter_notes: string[];
  recommended_augments?: AramAugmentRecommendation[];
  tradeoff: string;
}

export interface FailoverEvent {
  timestamp: number;
  from_provider: string;
  to_provider: string;
  reason: string;
  detail: string;
}

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  thinking_tokens: number;
  total_tokens: number;
  cached?: boolean;
}

export interface PredictedOpponent {
  champion: string;
  role: string;
  win_rate: number;
  pick_rate: number;
  signal?: string;
  reason: string;
}

export interface EnemyLaneBanClue {
  slot_label?: string;
  banned_champion?: string;
  inferred_role?: string;
  reason?: string;
}

export interface EnemySlotInference {
  role: string;
  champion?: string;
  banned_champion?: string;
  source?: string;
  reason?: string;
}

export interface LaneMatchupRead {
  game_mode?: GameModeType | string;
  mode_label?: string;
  my_role?: string;
  partner_role?: string;
  is_bot_duo?: boolean;
  pick_position_mode?: string;
  self_intent_champion?: string;
  ally_comp_archetype?: string;
  enemy_comp_archetype?: string;
  ally_lane_partner?: string;
  enemy_lane_partner?: string;
  enemy_lane_opponent?: string;
  enemy_lane_status?: "revealed_assigned" | "revealed_inferred" | "predicted" | "none" | string;
  enemy_lane_reason?: string;
  enemy_lane_ban_clue?: EnemyLaneBanClue;
  predicted_lane_opponents?: PredictedOpponent[];
  enemy_role_assignments?: Record<string, string>;
  enemy_slot_inferences?: Record<string, EnemySlotInference>;
  current_champion?: string;
  bench_count?: number;
  bench_champions?: string[];
  ally_comp_gap?: string;
}

export interface DraftRecommendationResponse {
  turn_type: "ban" | "pick";
  strategic_summary: string;
  team_comp_gap: string;
  recommendations: ChampionRecommendation[];
  role: string;
  game_mode?: GameModeType | string;
  provider_used: string;
  model_used: string;
  usage: TokenUsage;
  failover_events: FailoverEvent[];
  data_sources: Record<string, string>;
  opgg_ranking_priority: "win_rate" | "tier" | string;
  evaluated_candidates_count: number;
  board_picks_considered: {
    allies_locked?: string[];
    allies_hovered?: string[];
    enemies_revealed?: string[];
    bans?: string[];
    bench?: string[];
  };
  lane_matchup_read?: LaneMatchupRead;
  compliance_verified: boolean;
  compliance_notes: string[];
  latency_ms: number;
  generated_at: number;
  auto_pushed: boolean;
  is_preliminary?: boolean;
}

export interface OpggMetaEntry {
  champion_name: string;
  champion_key: string;
  icon_url: string;
  damage_type: string;
  role: string;
  tier: number;
  win_rate: number;
  win_rate_rank: number;
  pick_rate: number;
  ban_rate: number;
  games?: number;
  strong_against: { opponent: string; win_rate: number; delta: number; games: number }[];
  weak_against: { opponent: string; win_rate: number; delta: number; games: number }[];
  synergies: { ally: string; win_rate: number; synergy_delta: number }[];
  top_augments?: {
    id: number;
    name: string;
    key?: string;
    description: string;
    icon_url?: string;
    rarity?: string;
    tier: number;
    performance?: number;
    popular?: number;
    strength_score?: number;
    percentile?: number;
  }[];
  personal_win_rate: number | null;
  personal_games: number;
  mastery_points: number;
  data_source: string;
}

export interface OpggMetaResponse {
  role: string;
  game_mode?: GameModeType | string;
  ranking_priority: "win_rate" | "tier" | string;
  min_pick_rate: number;
  tier_filter: string;
  data_source?: string;
  count: number;
  champions: OpggMetaEntry[];
}

export interface ChampionCatalogItem {
  champion_id: number;
  key: string;
  name: string;
  roles: string[];
  damage_type: string;
  traits: string[];
  icon_url: string;
}

export interface ProviderHealth {
  provider_id: string;
  display_name: string;
  enabled: boolean;
  model: string;
  status: "ready" | "active" | "exhausted" | "unavailable" | "disabled";
  reason: string;
  session_tokens_used: number;
  session_tokens_saved?: number;
  cache_hits?: number;
  soft_token_budget: number;
  requests_served: number;
  cooldown_remaining_seconds: number;
  quota_note: string;
  daily_requests_used?: number;
  daily_tokens_used?: number;
  monthly_tokens_used?: number;
  monthly_usd_used?: number;
  daily_request_cap?: number;
  monthly_usd_cap?: number;
  budget_blocked_reason?: string;
  relay_configured?: boolean;
}

export interface ChampionMasterySummary {
  champion_id: number;
  champion_name: string;
  champion_key: string;
  icon_url: string;
  mastery_level: number;
  mastery_points: number;
  last_play_time?: number;
}

export interface RecentChampionPerf {
  champion_id: number;
  champion_name: string;
  champion_key: string;
  icon_url: string;
  games: number;
  wins: number;
  losses: number;
  win_rate: number;
  avg_kills: number;
  avg_deaths: number;
  avg_assists: number;
  kda: number;
  avg_cs_per_min: number;
  primary_role: string;
  recent_streak: string;
  recent_games?: number;
  recent_win_rate?: number | null;
  last_played_ms?: number;
  trend_delta?: number;
}

export interface PlaystyleAxes {
  lane: number;
  scale: number;
  tf: number;
  aggro: number;
  surv: number;
  macro: number;
}

export interface GameLengthBucket {
  games: number;
  wins: number;
  win_rate: number;
  avg_dpm: number;
}

export interface WinConditionProfile {
  win_games: number;
  loss_games: number;
  lane_win_method: string;
  win_lane_avg: number;
  loss_lane_avg: number;
  win_tf_avg: number;
  loss_tf_avg: number;
  win_surv_avg: number;
  loss_surv_avg: number;
  ahead_lane_games: number;
  ahead_lane_win_rate: number | null;
  behind_lane_games: number;
  behind_lane_win_rate: number | null;
  account_streak: string;
  recent_10_win_rate: number | null;
  momentum_delta: number;
  primary_win_path: string;
}

export interface PlayerPlaystyleProfile {
  archetype: string;
  summary: string;
  sample_games: number;
  confidence: number;
  axes: PlaystyleAxes;
  by_role: Record<string, PlaystyleAxes>;
  by_role_games: Record<string, number>;
  duration_curve: Record<string, GameLengthBucket>;
  win_conditions?: WinConditionProfile;
  highlights: string[];
  preferred_traits: string[];
  ban_vulnerabilities: string[];
  data_fingerprint: string;
  ai_refined: boolean;
  ai_model: string;
  updated_at: number;
}

export interface PlayerProfile {
  riot_id: string;
  game_name: string;
  tag_line: string;
  platform: string;
  region: string;
  puuid: string;
  primary_role: string;
  total_recent_games: number;
  recent_win_rate: number;
  account_streak?: string;
  recent_10_win_rate?: number | null;
  momentum_delta?: number;
  masteries: ChampionMasterySummary[];
  recent_champions: RecentChampionPerf[];
  comfort_pool: string[];
  data_source: string;
  synced_at: number;
  playstyle?: PlayerPlaystyleProfile | null;
  auto_detected?: boolean;
}

export interface SimulatorScenario {
  scenario_id: string;
  title: string;
  role: string;
  game_mode?: GameModeType;
  description: string;
  step_count: number;
}

export interface SimulatorScenariosResponse {
  active_scenario_id: string;
  step_index: number;
  scenarios: SimulatorScenario[];
}

export interface ProviderConfig {
  enabled: boolean;
  model: string;
  soft_token_budget: number;
  daily_request_cap?: number;
  daily_token_cap?: number;
  monthly_request_cap?: number;
  monthly_token_cap?: number;
  monthly_usd_cap?: number;
  timeout_seconds: number;
  cli_binary?: string;
  base_url?: string;
  thinking_level?: "minimal" | "low" | "medium" | "high";
  service_tier?: "standard" | "priority";
  use_opgg_mcp_directly?: boolean;
}

export interface OverlayConfig {
  enabled: boolean;
  auto_show_on_augment: boolean;
  auto_hide_after_pick: boolean;
  auto_scan_ocr: boolean;
  position: "top" | "bottom" | "top_right";
  opacity: number;
  compact_mode: boolean;
}

export interface AppConfig {
  riot: {
    game_name: string;
    tag_line: string;
    platform: string;
    region: string;
    preferred_role: RoleName;
    match_history_count: number;
  };
  opgg: {
    mcp_url: string;
    tier: string;
    ranking_priority: "win_rate" | "tier";
    min_pick_rate: number;
    cache_ttl_seconds: number;
  };
  lcu: {
    enabled: boolean;
    lockfile_path: string;
    poll_interval_seconds: number;
  };
  llm: {
    provider_order: string[];
    providers: Record<string, ProviderConfig>;
    simulate_antigravity_exhausted: boolean;
  };
  notifications: {
    auto_push_on_turn: boolean;
    sound_alerts: boolean;
    browser_notifications: boolean;
  };
  updates?: {
    enabled: boolean;
    auto_install: boolean;
    check_interval_hours: number;
    github_repo: string;
  };
  overlay?: OverlayConfig;
}

export interface UpdateStatus {
  state:
    | "idle"
    | "checking"
    | "up_to_date"
    | "available"
    | "downloading"
    | "verifying"
    | "ready_to_install"
    | "installing"
    | "error";
  current_version: string;
  latest_version: string;
  update_available: boolean;
  release_name: string;
  release_notes: string;
  release_url: string;
  published_at: string;
  asset_name: string;
  asset_url: string;
  asset_size_bytes: number;
  downloaded_bytes: number;
  progress_pct: number;
  sha256_verified: boolean;
  install_mode: "windows_installer" | "windows_portable" | "macos_dmg" | "linux_tarball" | "source";
  can_auto_install: boolean;
  deferred_reason: string;
  auto_install_countdown: number;
  checked_at: number;
  error: string;
}

export interface ComplianceCheckResult {
  check_id: string;
  title: string;
  category: string;
  passed: boolean;
  details: string;
  reference: string;
}

export interface ComplianceAuditReport {
  passed: boolean;
  passed_count: number;
  total_count: number;
  allowed_lcu_endpoints: string[];
  legal_disclaimer: string;
  checks: ComplianceCheckResult[];
}

export interface LiveGameState {
  in_game: boolean;
  source: "live_client_api" | "champ_select_carryover" | "offline" | string;
  game_mode: string;
  normalized_mode: string;
  is_mayhem: boolean;
  map_number: number;
  champion_name: string;
  champion_key: string;
  champion_id: number;
  icon_url: string;
  level: number;
  game_time_seconds: number;
  is_dead: boolean;
  items: string[];
  ally_champions?: string[];
  enemy_champions?: string[];
  enemy_tank_count?: number;
  enemy_ranged_count?: number;
  enemy_assassin_dive_count?: number;
  enemy_healer_count?: number;
  build_archetype?: string;
  my_stats?: {
    abilityPower?: number;
    attackDamage?: number;
    attackSpeed?: number;
    critChance?: number;
    maxHealth?: number;
    armor?: number;
    magicResist?: number;
    abilityHaste?: number;
  };
  augment_breakpoints: number[];
  unlocked_augment_slots: number;
  augment_round?: number;
  current_augment_milestone: number;
  next_augment_level: number | null;
  can_select_augment_now: boolean;
}

export type AugmentRarity = "silver" | "gold" | "prismatic" | "unknown";

export interface MayhemCatalogAugment {
  id: number;
  name: string;
  key: string;
  description: string;
  icon_url: string;
  rarity: AugmentRarity | string;
  tier: number; // True OP.GG scale: 0=S+, 1=S, 2=A, 3=B, 4=C, 5=D
  grade: string;
  performance: number;
  popular: number;
  strength_score: number;
  percentile: number;
}

export interface MayhemAugmentsCatalogResponse {
  champion_name: string;
  champion_key: string;
  champion_id: number;
  icon_url: string;
  data_source: string;
  uses_llm: boolean;
  rarity_filter: string;
  total_count: number;
  filtered_count: number;
  counts_by_rarity: Record<string, number>;
  counts_by_grade: Record<string, number>;
  augments: MayhemCatalogAugment[];
}

export type MayhemRefreshVerdict =
  | "LOCK_IN"
  | "KEEP_OR_FREE_ROLL"
  | "REFRESH_WEAK_SLOTS"
  | "REFRESH_ALL"
  | "PICK_BEST_NO_REFRESH";

export type MayhemSlotAction =
  | "LOCK_IN"
  | "KEEP_BACKUP"
  | "FREE_ROLL"
  | "REFRESH"
  | "NO_REFRESH_LEFT";

export interface EvaluatedAugmentOption {
  rank: number;
  slot_index: number;
  query: string;
  matched: boolean;
  id: number;
  name: string;
  rarity: string;
  tier: number;
  grade: string;
  strength_score: number;
  base_strength_score?: number;
  effective_strength_score?: number;
  effective_grade?: string;
  context_delta?: number;
  synergy_delta?: number;
  build_delta?: number;
  matchup_delta?: number;
  timing_delta?: number;
  sample_confidence?: "high" | "medium" | "low" | string;
  strength_band?: string;
  factor_tags?: string[];
  percentile: number;
  pool_rank: number;
  pool_total: number;
  popular: number;
  icon_url: string;
  description: string;
  refresh_available: boolean;
  slot_action: MayhemSlotAction;
  reason: string;
}

export interface ChaseTargetAugment {
  id: number;
  name: string;
  rarity: string;
  tier: number;
  grade: string;
  strength_score: number;
  base_strength_score?: number;
  context_delta?: number;
  percentile: number;
  icon_url: string;
  description: string;
}

export interface MayhemAugmentEvaluation {
  champion_name: string;
  data_source: string;
  uses_llm: boolean;
  engine: string;
  active_rarity: string;
  refresh_target_rarity: string;
  command_line_headliner: boolean;
  verdict: MayhemRefreshVerdict;
  should_refresh: boolean;
  recommended_pick: string;
  recommended_pick_grade: string;
  recommended_pick_slot: number;
  slots_to_refresh: number[];
  headline: string;
  detail: string;
  context_summary?: string[];
  refresh_factors?: string[];
  pool_total: number;
  pool_remaining: number;
  better_remaining_count: number;
  s_plus_remaining_count: number;
  s_or_better_remaining_count: number;
  upgrade_probability_pct: number;
  single_slot_upgrade_pct: number;
  top_tier_hit_pct: number;
  s_plus_hit_pct: number;
  expected_strength_gain: number;
  ranked_options: EvaluatedAugmentOption[];
  top_chase_targets: ChaseTargetAugment[];
  compliance_verified: boolean;
}

export interface MayhemOverlayState {
  visible: boolean;
  native_overlay_supported: boolean;
  ocr_backend: string;
  ocr_scanning: boolean;
  source: "manual" | "auto_ocr" | "picked" | "idle" | string;
  champion_name: string;
  champion_icon_url: string;
  offered: string[];
  rarity: "auto" | "silver" | "gold" | "prismatic" | string;
  refreshes_available: boolean[];
  picked_augments: string[];
  already_seen: string[];
  command_line_headliner: boolean;
  detection_confidence: number;
  last_scan_latency_ms: number;
  last_scan_error: string;
  last_ocr_scan_at?: number;
  evaluation: MayhemAugmentEvaluation | null;
  auto_show_on_augment: boolean;
  auto_hide_after_pick: boolean;
  auto_scan_ocr: boolean;
  position: "top" | "bottom" | "top_right" | string;
  opacity: number;
  compact_mode: boolean;
}

export interface MayhemOverlayActionPayload {
  action:
    | "pick_slot"
    | "refresh_slot"
    | "set_slots"
    | "set_picked"
    | "clear_offer"
    | "reset_match"
    | "toggle_compact";
  slot_index?: number | null;
  augment_name?: string;
  offered?: string[];
  rarity?: "auto" | "silver" | "gold" | "prismatic";
  refreshes_available?: boolean[];
  picked_augments?: string[];
  already_seen?: string[];
  champion_name?: string;
  command_line_headliner?: boolean;
}

export interface PlayerSyncRequest {
  game_name: string;
  tag_line: string;
  platform: string;
  preferred_role: string;
  force_refresh?: boolean;
  persist?: boolean;
}

export interface ConfigUpdate {
  riot?: Partial<AppConfig["riot"]>;
  opgg?: Partial<AppConfig["opgg"]>;
  lcu?: Partial<AppConfig["lcu"]>;
  llm?: {
    provider_order?: string[];
    providers?: Record<string, Partial<ProviderConfig>>;
    simulate_antigravity_exhausted?: boolean;
  };
  notifications?: Partial<AppConfig["notifications"]>;
  updates?: Partial<NonNullable<AppConfig["updates"]>>;
  overlay?: Partial<NonNullable<AppConfig["overlay"]>>;
  secrets?: Record<string, string>;
  clear_secrets?: string[];
  persist?: boolean;
  persist_secrets?: boolean;
}

export interface SimulatorStepResponse {
  draft_state: DraftState;
  latest_recommendation: DraftRecommendationResponse | null;
  step_index?: number;
}

export interface BootstrapPayload {
  app: string;
  version: string;
  ddragon_patch?: string;
  config: AppConfig;
  secrets_status: {
    riot_api_key_configured: boolean;
    gemini_api_key_configured: boolean;
    openai_api_key_configured: boolean;
    gemini_relay_passcode_configured?: boolean;
  };
  providers: ProviderHealth[];
  failover_history: FailoverEvent[];
  player_profile: PlayerProfile | null;
  draft_state: DraftState;
  live_game?: LiveGameState;
  overlay_state?: MayhemOverlayState;
  suggested_mayhem_champion?: string;
  latest_recommendation: DraftRecommendationResponse | null;
  update_status?: UpdateStatus;
  simulator_scenarios: SimulatorScenario[];
  legal_disclaimer: string;
}
