// queries.js

// SELECT DISTINCT A.Symbol, B.COMPANY_NAME AS Name,
//   "Accumulation" AS 'Signal Type',
//   DATE(Date) AS 'Signal Date'
//   FROM SIGNAL_ACCUMULATION_STEADY AS A
//   LEFT JOIN STOCK_DETAILS AS B
//     ON A.Symbol = B.Symbol
//   WHERE B.EXCHANGE != 'BSE'
//   ORDER BY "Signal Date" DESC, A.AD_Slope DESC, A.Avg_Volume_Spike DESC;

window.QUERY_SIGNAL_ACCUMULATION = `
  SELECT DISTINCT 
    A.Symbol, 
    COALESCE(B.COMPANY_NAME, A.Symbol) AS 'Company Name',
    A.Signal_Type AS 'Signal Type',
    DATE(A.Signal_date) AS 'Signal Date',

    CAST(ROUND(A.Updated_Signal_Price,0) AS INTEGER) AS 'Signal Price',
    CAST(ROUND(A.current_price,0) AS INTEGER) AS 'Current Price',

    -- 🎯 Reality
    CAST(ROUND(A.ret_sinceSignal,0) AS INTEGER) || '%' AS 'Current Return %',

    -- 🚀 Best Case
    CAST(ROUND(A.ret_1w_max,0) AS INTEGER) || '%' AS '1W Best %',
    CAST(ROUND(A.ret_1m_max,0) AS INTEGER) || '%' AS '1M Best %',
    CAST(ROUND(A.ret_3m_max,0) AS INTEGER) || '%' AS '3M Best %',
    CAST(ROUND(A.ret_6m_max,0) AS INTEGER) || '%' AS '6M Best %',

    -- Add this (overall max)
    CAST(ROUND(A.ret_sinceSignal_max,0) AS INTEGER) || '%' AS 'Max Return %',

    -- 🔻 Risk
    CAST(ROUND(A.ret_sinceSignal_dd,0) AS INTEGER) || '%' AS 'Max Drawdown %',

    -- ⚡ Behavior
    coalesce(A.ret_1y_time_to_peak, A.ret_3m_time_to_peak, A.ret_1m_time_to_peak,
    A.ret_2w_time_to_peak, A.ret_1w_time_to_peak) AS 'Days to Peak',
    CAST(ROUND(coalesce(A.ret_1y_peak_to_end, A.ret_3m_peak_to_end, A.ret_1m_peak_to_end,
    A.ret_2w_peak_to_end, A.ret_1w_peak_to_end),0) AS INTEGER) || '%' AS 'Change From Peak %'

  FROM SIGNAL_RETURNS AS A
  LEFT JOIN (
    SELECT UPPER(TRIM(SYMBOL)) AS SYM_KEY, COMPANY_NAME
    FROM (
      SELECT SYMBOL, COMPANY_NAME,
        ROW_NUMBER() OVER (
          PARTITION BY UPPER(TRIM(SYMBOL))
          ORDER BY UPDATE_DATE DESC,
                   CASE UPPER(TRIM(EXCHANGE)) WHEN 'BOTH' THEN 0 WHEN 'NSE' THEN 1 ELSE 2 END ASC
        ) AS rn
      FROM STOCK_DETAILS
    )
    WHERE rn = 1
  ) AS B
    ON UPPER(TRIM(A.Symbol)) = B.SYM_KEY

  ORDER BY DATE(A.Signal_date) DESC, A.Signal_Rank ASC
  ;
`;

window.QUERY_SIGNAL_ACCUMULATION_12M = window.QUERY_SIGNAL_ACCUMULATION.replace(
  "ORDER BY DATE(A.Signal_date) DESC, A.Signal_Rank ASC",
  "WHERE DATE(A.Signal_date) >= DATE((SELECT MAX(DATE(Signal_date)) FROM SIGNAL_RETURNS), '-365 days')\n  ORDER BY DATE(A.Signal_date) DESC, A.Signal_Rank ASC"
);

window.QUERY_RECOMMENDATIONS = `
  SELECT
    Priority_Rank,
    Symbol,
    Company_Name AS 'Company Name',
    Signal_Type AS 'Signal Type',
    DATE(Signal_Date) AS 'Signal Date',
    Days_Since_Signal,
    Signal_Price AS 'Signal Price',
    Entry_Zone_Low,
    Entry_Zone_High,
    EMA20_Price,
    Pct_Above_EMA20,
    Climax_Warning,
    Sequence_Tag,
    Current_Price AS 'Current Price',
    Return_Since_Signal_Pct AS 'Return %',
    Best_Horizon,
    Confidence_Score AS 'Score',
    Action,
    Trade_Status,
    Target1_Price,
    Expected_Profit_Pct,
    Stop_Loss_Price,
    Expected_Loss_Pct,
    Trail_Stop_Pct,
    RR_Ratio,
    Max_Hold_Days,
    Expected_Net_Return_Pct,
    Prob_Profit_Pct,
    Position_Size_Hint,
    Score_1M,
    Score_3M,
    Score_6M,
    Action_1M,
    Action_3M,
    Action_6M,
    Status_1M,
    Status_3M,
    Status_6M,
    Target1_1M,
    Target1_3M,
    Target1_6M,
    SL_1M,
    SL_3M,
    SL_6M,
    Exp_Net_1M,
    Exp_Net_3M,
    Exp_Net_6M,
    Prior_Signals_Count,
    Market_Breadth_Regime,
    Breadth_WR_1M_Pct,
    Stage2_Trend,
    Pct_From_52WH,
    VCR_10_50,
    Live_RSI50,
    AD_Trend_Up,
    Delivery_Pct,
    Deliv_EMA5,
    Deliv_EMA20,
    Deliv_EMA50,
    Deliv_Spike,
    Archetype_Match,
    Hist_Win_Rate_1M_Pct AS 'Hist 1M Win %',
    Rationale
  FROM SIGNAL_RECOMMENDATIONS
  ORDER BY Confidence_Score DESC, Signal_Date DESC
  ;
`;

window.QUERY_SIGNAL_PERFORMANCE_SUMMARY = `
  SELECT
    Signal_Type,
    Horizon,
    Matured_Signals,
    Win_Rate_Pct,
    Avg_Return_Pct,
    Median_Return_Pct,
    Med_Max_Gain_Pct,
    Win_P25_DD_Pct,
    Med_Days_To_Peak,
    Net_Expectancy_Pct,
    Profit_Factor
  FROM SIGNAL_PERFORMANCE_SUMMARY
  ORDER BY Signal_Type, Horizon
  ;
`;

window.QUERY_MODEL_PERFORMANCE_LOG = `
  SELECT
    Horizon,
    Tier,
    OOS_Signals,
    Win_Rate_Pct,
    Net_Expectancy_Pct,
    Profit_Factor,
    Avg_Win_Pct,
    Avg_Loss_Pct
  FROM MODEL_PERFORMANCE_LOG
  ORDER BY Horizon, Tier
  ;
`;

window.QUERY_MARKET_PULSE = `
  SELECT
    Index_Name,
    Ticker,
    Category,
    As_Of_Date,
    Close,
    Ret_1W_Pct,
    Ret_1M_Pct,
    Ret_3M_Pct,
    Ret_6M_Pct,
    Pct_Vs_EMA50,
    Pct_Vs_EMA200,
    Trend,
    RS_1M_Vs_Nifty500,
    RS_3M_Vs_Nifty500,
    Verdict
  FROM MARKET_PULSE
  ORDER BY CASE Category WHEN 'BROAD' THEN 0 WHEN 'CAP_TIER' THEN 1 ELSE 2 END, RS_3M_Vs_Nifty500 DESC
  ;
`;
// script.js
//ORDER BY  7 DESC,8 DESC,9 DESC,10 DESC,11 DESC,12 DESC,13 DESC
// ROUND(A.ret_1m_pct_days_profit * 100,0) || '%' AS 'Days in Profit %'
