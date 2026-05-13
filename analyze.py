#!env/bin/python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import os

# Настройка стилей для графиков (подходят для научных статей)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 12

def load_and_prep_data(file_path, value_col_name):
    """Загрузка CSV без заголовков и приведение к дневной дискретизации"""
    df = pd.read_csv(file_path, header=None, names=['date', value_col_name])
    df['date'] = pd.to_datetime(df['date']).dt.normalize() # Оставляем только день
    # На случай дублей в один день берем среднее
    df = df.groupby('date').mean().reset_index()
    df.set_index('date', inplace=True)
    return df

def main():
    print("="*60)
    print("ЭТАП 1: ЗАГРУЗКА И ОЧИСТКА ДАННЫХ")
    print("="*60)
    
    # 1. Загрузка данных
    df_temp = load_and_prep_data('kokomeren_airTC_hymetd.csv', 'temperature')
    df_precip = load_and_prep_data('kokomeren_rain_tot_hymetd.csv', 'precipitation')
    df_water = load_and_prep_data('toktogul_median_riverlake.csv', 'water_level')
    
    # 2. Объединение в один DataFrame (дневной шаг)
    df = df_temp.join(df_precip, how='outer').join(df_water, how='outer')
    df = df.sort_index()
    
    # Очистка и фильтрация
    # Для уровня воды: линейная интерполяция между пролетами спутника + сглаживание
    df['water_level_interp'] = df['water_level'].interpolate(method='time')
    df['water_level_smooth'] = df['water_level_interp'].rolling(window=7, center=True, min_periods=1).mean()
    
    # Для температуры: 7-дневное скользящее среднее (убираем суточный шум)
    df['temp_smooth'] = df['temperature'].rolling(window=7, center=True, min_periods=1).mean()
    
    # Для осадков: кумулятивная сумма за 14 дней (накопленный эффект влаги)
    df['precip_rolling_sum'] = df['precipitation'].rolling(window=14, min_periods=1).sum()
    
    # Расчет индекса засушливости SPI-30 (Standardized Precipitation Anomaly для 30 дней)
    df['precip_30d_sum'] = df['precipitation'].rolling(window=30, min_periods=10).sum()
    df['SPI_30'] = (df['precip_30d_sum'] - df['precip_30d_sum'].mean()) / df['precip_30d_sum'].std()
    
    # Рабочий датасет без пропусков (для стат. анализа)
    df_clean = df.dropna(subset=['temp_smooth', 'SPI_30', 'water_level_smooth']).copy()
    
    print(f"Данные успешно объединены. Период исследования: с {df_clean.index.min().date()} по {df_clean.index.max().date()}\n")

    print("="*60)
    print("ЭТАП 2: РАСЧЕТ ТРЕНДОВ")
    print("="*60)
    
    def calc_trend(series):
        x = np.arange(len(series))
        y = series.values
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        return slope, p_value

    slope_w, p_w = calc_trend(df_clean['water_level_smooth'])
    slope_t, p_t = calc_trend(df_clean['temp_smooth'])
    
    trend_w_year = slope_w * 365
    trend_t_year = slope_t * 365
    
    print("--- ВЫВОДЫ ДЛЯ СТАТЬИ (ТРЕНДЫ) ---")
    print(f"1. Динамика уровня воды: {trend_w_year:.3f} м/год (статистическая значимость p-value = {p_w:.4f})")
    if p_w < 0.05:
        dir_w = "снижения" if slope_w < 0 else "повышения"
        print(f"   Формулировка: За исследуемый период наблюдается статистически значимая тенденция {dir_w} уровня воды в водохранилище со скоростью {abs(trend_w_year):.2f} м/год.")
    else:
        print("   Формулировка: Ярко выраженного однонаправленного многолетнего тренда уровня воды не выявлено, преобладают сезонные колебания.")

    print("="*60)
    print("ЭТАП 3: КОРРЕЛЯЦИОННЫЙ АНАЛИЗ С ЛАГОМ")
    print("="*60)
    
    max_lag = 90 # Ищем задержку до 3 месяцев
    lags = np.arange(0, max_lag)
    corr_temp = []
    corr_spi = []
    
    for lag in lags:
        shifted_temp = df_clean['temp_smooth'].shift(lag)
        shifted_spi = df_clean['SPI_30'].shift(lag)
        
        # Для температуры
        valid_t = shifted_temp.notna()
        if valid_t.sum() > 30:
            r_t, _ = stats.pearsonr(shifted_temp[valid_t], df_clean['water_level_smooth'][valid_t])
            corr_temp.append(r_t)
        else:
            corr_temp.append(0)
            
        # Для индекса засушливости SPI
        valid_s = shifted_spi.notna()
        if valid_s.sum() > 30:
            r_s, _ = stats.pearsonr(shifted_spi[valid_s], df_clean['water_level_smooth'][valid_s])
            corr_spi.append(r_s)
        else:
            corr_spi.append(0)
            
    best_lag_temp = lags[np.argmax(np.abs(corr_temp))]
    best_r_temp = corr_temp[best_lag_temp]
    
    best_lag_spi = lags[np.argmax(np.abs(corr_spi))]
    best_r_spi = corr_spi[best_lag_spi]
    
    print("--- ВЫВОДЫ ДЛЯ СТАТЬИ (КОРРЕЛЯЦИЯ) ---")
    print(f"1. Максимальная корреляция уровня воды с ТЕМПЕРАТУРОЙ: r = {best_r_temp:.2f} при лаге {best_lag_temp} дней.")
    print(f"   Формулировка: Кросс-корреляционный анализ показал, что реакция уровня воды на изменение температуры происходит с задержкой в {best_lag_temp} дней (r={best_r_temp:.2f}), что указывает на термический фактор таяния.")
    
    print(f"2. Максимальная корреляция уровня воды с ИНДЕКСОМ SPI-30: r = {best_r_spi:.2f} при лаге {best_lag_spi} дней.")
    print(f"   Формулировка: Влияние атмосферных осадков (индекс SPI-30) на уровень водохранилища проявляется с задержкой около {best_lag_spi} дней (r={best_r_spi:.2f}). Это характеризует время добегания дождевого стока до чаши водохранилища.")

    print("\n" + "="*60)
    print("ЭТАП 4: ГЕНЕРАЦИЯ ГРАФИКОВ ДЛЯ СТАТЬИ")
    print("="*60)
    
    # --- График 1: Динамика уровня и температуры ---
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    color1 = '#1f77b4'
    ax1.set_xlabel('Дата', fontweight='bold')
    ax1.set_ylabel('Уровень воды (м)', color=color1, fontweight='bold')
    ax1.plot(df.index, df['water_level_smooth'], color=color1, linewidth=2, label='Уровень воды (интерполированный)')
    ax1.scatter(df.index, df['water_level'], color='navy', s=20, zorder=5, label='Спутниковые измерения')
    ax1.tick_params(axis='y', labelcolor=color1)
    
    ax2 = ax1.twinx()  
    color2 = '#d62728'
    ax2.set_ylabel('Температура (°C)', color=color2, fontweight='bold')  
    ax2.plot(df.index, df['temp_smooth'], color=color2, alpha=0.5, label='Температура воздуха')
    ax2.tick_params(axis='y', labelcolor=color2)
    
    # Добавляем легенду вместе
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', frameon=True, shadow=True)
    
    plt.title('Совмещенный график динамики уровня воды и температуры воздуха', pad=15)
    plt.tight_layout()
    plt.savefig('fig_1_dynamics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Создан график: fig_1_dynamics.png")

    # --- График 2: Кросс-корреляция ---
    plt.figure(figsize=(10, 5))
    plt.plot(lags, corr_temp, color='darkred', linewidth=2, label='Температура vs Уровень')
    plt.plot(lags, corr_spi, color='darkgreen', linewidth=2, label='Индекс SPI vs Уровень')
    
    # Выделяем точки максимума
    plt.scatter([best_lag_temp], [best_r_temp], color='red', s=50, zorder=5)
    plt.axvline(x=best_lag_temp, color='red', linestyle='--', alpha=0.4)
    plt.text(best_lag_temp + 2, best_r_temp - 0.05, f'Темп: лаг {best_lag_temp} дн. (r={best_r_temp:.2f})', fontsize=10)
    
    plt.scatter([best_lag_spi], [best_r_spi], color='green', s=50, zorder=5)
    plt.axvline(x=best_lag_spi, color='green', linestyle='--', alpha=0.4)
    plt.text(best_lag_spi + 2, best_r_spi + 0.05, f'SPI: лаг {best_lag_spi} дн. (r={best_r_spi:.2f})', fontsize=10)
    
    plt.xlabel('Временной лаг (сутки)', fontweight='bold')
    plt.ylabel('Коэффициент корреляции (r)', fontweight='bold')
    plt.title('Кросс-корреляционная функция климатического отклика', pad=15)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig('fig_2_cross_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Создан график: fig_2_cross_correlation.png")

    # --- График 3: Динамика индекса SPI и уровня воды ---
    fig, ax1 = plt.subplots(figsize=(12, 6))
    
    color1 = '#1f77b4'
    ax1.set_xlabel('Дата', fontweight='bold')
    ax1.set_ylabel('Уровень воды (м)', color=color1, fontweight='bold')
    ax1.plot(df.index, df['water_level_smooth'], color=color1, linewidth=2, label='Уровень воды')
    ax1.tick_params(axis='y', labelcolor=color1)
    
    ax2 = ax1.twinx()  
    color2 = 'seagreen'
    ax2.set_ylabel('Индекс засушливости (SPI-30)', color=color2, fontweight='bold')  
    ax2.fill_between(df.index, df['SPI_30'], 0, where=(df['SPI_30'] > 0), color='dodgerblue', alpha=0.5, label='Влажный период (SPI > 0)')
    ax2.fill_between(df.index, df['SPI_30'], 0, where=(df['SPI_30'] < 0), color='tomato', alpha=0.5, label='Засушливый период (SPI < 0)')
    ax2.plot(df.index, df['SPI_30'], color=color2, linewidth=1, alpha=0.8)
    ax2.axhline(0, color='black', linewidth=1, linestyle='--')
    ax2.tick_params(axis='y', labelcolor=color2)
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', frameon=True, shadow=True)
    
    plt.title('Динамика уровня воды на фоне периодов засухи/увлажнения (SPI-30)', pad=15)
    plt.tight_layout()
    plt.savefig('fig_3_spi_dynamics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Создан график: fig_3_spi_dynamics.png")

if __name__ == "__main__":
    main()
