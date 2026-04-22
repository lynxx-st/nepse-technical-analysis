from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class InvestorProfile:
    buy_price: float
    quantity: int
    risk_tolerance: str


@dataclass
class IndicatorReading:
    name: str
    value: float
    signal: str  # "bullish", "bearish", "neutral"
    explanation: str


@dataclass
class KeyLevel:
    price: float
    strength: str  # "Weak", "Moderate", "Strong"
    level_type: str  # "Pivot", "Fibonacci", "Volume-Node", "Trendline", "Cluster"
    distance_pct: float


@dataclass
class ForecastBand:
    label: str
    price: float
    move_from_current_pct: float
    move_from_entry_pct: float
    probability_pct: float


@dataclass
class ForecastHorizon:
    name: str
    days: int
    bearish: ForecastBand
    base: ForecastBand
    bullish: ForecastBand
    confidence: str
    narrative: str
    drivers: List[str]


@dataclass
class PatternSignal:
    name: str
    category: str
    bias: str
    state: str
    strength: float
    reliability_tier: str
    volume_confirmed: bool
    breakout_level: Optional[float]
    invalidation: Optional[float]
    measured_target: Optional[float]
    realistic_target: Optional[float]
    aggressive_target: Optional[float]
    stretch_target: Optional[float]
    notes: List[str]
    start_index: Optional[int] = None
    end_index: Optional[int] = None


@dataclass
class RiskMetrics:
    atr_14: float
    atr_pct: float
    annualized_volatility_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    var_95_pct: float
    expected_move_5d_pct: float
    risk_heat: str  # "Low", "Moderate", "High", "Extreme"


@dataclass
class MomentumHealth:
    classification: str  # "Building", "Peaking", "Fading", "Turning", "Neutral"
    description: str
    rsi_divergence: Optional[str]  # "bullish", "bearish", "hidden_bullish", "hidden_bearish", None
    macd_divergence: Optional[str]


@dataclass
class NarrativeSections:
    executive: str
    what_is_happening: str
    what_could_happen_next: str
    what_to_watch: str
    risk_assessment: str
    situation_tag: str


@dataclass
class StrategyPlan:
    stance: str
    confidence: str
    score: float
    trend: str
    regime: str
    stop_loss: float
    invalidation: float
    sell_zone_low: float
    sell_zone_high: float
    add_on_dip: Optional[float]
    breakout_entry: Optional[float]
    pullback_entry: Optional[float]
    actionability: str
    target_1: float
    target_2: float
    realistic_target: float
    aggressive_target: float
    stretch_target: Optional[float]
    risk_reward_ratio: float
    risk_reward_realistic: float
    risk_reward_aggressive: float
    realistic_profit_margin_current_pct: float
    aggressive_profit_margin_current_pct: float
    realistic_profit_margin_entry_pct: float
    aggressive_profit_margin_entry_pct: float
    unrealized_pl: float
    unrealized_pl_pct: float
    summary: str
    volume_commentary: str
    action_points: List[str]
    position_size_commentary: str
    trailing_stop_commentary: Optional[str]


@dataclass
class ChartArtifacts:
    price_chart: Optional[Path] = None
    scenario_chart: Optional[Path] = None


@dataclass
class AnalysisResult:
    ticker: str
    input_file: Path
    output_dir: Path
    latest_close: float
    decision: str
    confidence: str
    score: float
    trend: str
    regime: str
    indicators: Dict[str, float]
    indicator_readings: List[IndicatorReading]
    indicator_breakdown: Dict[str, float]
    bullish_factors: List[str]
    bearish_factors: List[str]
    supports: List[KeyLevel]
    resistances: List[KeyLevel]
    fibonacci_levels: Dict[str, float]
    pivot_levels: Dict[str, float]
    trendlines: Dict[str, float]
    performance: Dict[str, float]
    risk_metrics: RiskMetrics
    momentum_health: MomentumHealth
    volume_analysis: Dict[str, float | str | bool]
    detected_patterns: List[PatternSignal]
    pattern_score: float
    investor_profile: InvestorProfile
    forecasts: List[ForecastHorizon]
    strategy: StrategyPlan
    narrative: NarrativeSections
    charts: ChartArtifacts = field(default_factory=ChartArtifacts)
    summary_text: str = ""
    docx_path: Optional[Path] = None
    json_path: Optional[Path] = None
    summary_path: Optional[Path] = None

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["input_file"] = str(self.input_file)
        data["output_dir"] = str(self.output_dir)
        if self.docx_path is not None:
            data["docx_path"] = str(self.docx_path)
        if self.json_path is not None:
            data["json_path"] = str(self.json_path)
        if self.summary_path is not None:
            data["summary_path"] = str(self.summary_path)
        if self.charts.price_chart is not None:
            data["charts"]["price_chart"] = str(self.charts.price_chart)
        if self.charts.scenario_chart is not None:
            data["charts"]["scenario_chart"] = str(self.charts.scenario_chart)
        return data
