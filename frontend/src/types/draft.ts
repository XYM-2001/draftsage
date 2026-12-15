export type RoleName = "TOP" | "JUNGLE" | "MIDDLE" | "BOTTOM" | "UTILITY";
export type GameModeType = "draft" | "aram" | "aram_mayhem";

export interface DraftSlot {
  cell_id: number;
  display_label: string;
  is_self: boolean;
  assigned_role: string;
  champion_id: number;
  champion_name: string;
  champion_key: string;
  icon_url: string;
  intent_champion_name: string;
  is_acting_now: boolean;
  action_type: string;
  locked_in: boolean;
}

export interface BanEntry {
  champion_id: number;
  champion_name: string;
  champion_key: string;
  icon_url: string;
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
  tank_count: number;
  engage_count: number;
  peel_count: number;
  dive_count: number;
  assassin_count: number;
  poke_count: number;
  picked_count: number;
  needed_damage_type: string;
  needs_engage: boolean;
  threat_tags: string[];
  gap_summary: string;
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
  my_team: DraftSlot[];
  their_team: DraftSlot[];
  my_bans: BanEntry[];
  their_bans: BanEntry[];
  bench_enabled?: boolean;
  bench_champions?: BenchChampion[];
  rerolls_remaining?: number;
  team_comp: TeamCompSummary;
  enemy_comp: TeamCompSummary;
  anonymized: boolean;
  draft_fingerprint: string;
  scenario_name: string;
}

export interface AramAugmentRecommendation {
  id: number;
  name: string;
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
}

export interface PredictedOpponent {
  champion: string;
  role: string;
  win_rate: number;
  pick_rate: number;
  reason: string;
}

export interface LaneMatchupRead {
  game_mode?: GameModeType | string;
  mode_label?: string;
  my_role?: string;
  partner_role?: string;
  is_bot_duo?: boolean;
  ally_lane_partner?: string;
  enemy_lane_partner?: string;
  enemy_lane_opponent?: string;
  enemy_lane_status?: "revealed_assigned" | "revealed_inferred" | "predicted" | "none" | string;
  enemy_lane_reason?: string;
  predicted_lane_opponents?: PredictedOpponent[];
  enemy_role_assignments?: Record<string, string>;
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
  top_augments?: { id: number; name: string; description: string; tier: number; performance?: number }[];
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
  soft_token_budget: number;
  requests_served: number;
  cooldown_remaining_seconds: number;
  quota_note: string;
}

export interface ChampionMasterySummary {
  champion_id: number;
  champion_name: string;
  champion_key: string;
  icon_url: string;
  mastery_level: number;
  mastery_points: number;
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
  masteries: ChampionMasterySummary[];
  recent_champions: RecentChampionPerf[];
  comfort_pool: string[];
  data_source: string;
  synced_at: number;
}

export interface SimulatorScenario {
  scenario_id: string;
  title: string;
  role: string;
  game_mode?: GameModeType;
  description: string;
  step_count: number;
}

export interface ProviderConfig {
  enabled: boolean;
  model: string;
  soft_token_budget: number;
  timeout_seconds: number;
  cli_binary?: string;
  base_url?: string;
  thinking_level?: "minimal" | "low" | "medium" | "high";
  use_opgg_mcp_directly?: boolean;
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

export interface BootstrapPayload {
  app: string;
  version: string;
  config: AppConfig;
  secrets_status: {
    riot_api_key_configured: boolean;
    gemini_api_key_configured: boolean;
    openai_api_key_configured: boolean;
  };
  providers: ProviderHealth[];
  failover_history: FailoverEvent[];
  player_profile: PlayerProfile | null;
  draft_state: DraftState;
  latest_recommendation: DraftRecommendationResponse | null;
  simulator_scenarios: SimulatorScenario[];
  legal_disclaimer: string;
}
