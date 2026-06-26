#!env/bin/python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy.stats as stats
import os
from itertools import combinations

# Настройка стилей для графиков (подходят для научных статей)
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 12


def mann_kendall_test(series):
    """Непараметрический тест Манна-Кендалла на наличие монотонного тренда.
    Возвращает: S-статистику, z-значение, p-value, направление тренда."""
    x = np.asarray(series)
    n = len(x)
    
    # Расчёт S-статистики
    s = 0
    for k in range(n - 1):
        for j in range(k + 1, n):
            s += np.sign(x[j] - x[k])
    
    # Уникальные группы связей
    unique_x, tp = np.unique(x, return_counts=True)
    g = len(tp[tp > 1])  # количество групп связей
    
    # Дисперсия с поправкой на связи
    var_s = (n * (n - 1) * (2 * n + 5)) / 18
    if g > 0:
        for t in tp[tp > 1]:
            var_s -= (t * (t - 1) * (2 * t + 5)) / 18
    
    # Z-статистика
    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0
    
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    
    if s > 0:
        trend = 'возрастающий'
    elif s < 0:
        trend = 'убывающий'
    else:
        trend = 'отсутствует'
    
    return s, z, p_value, trend


def sens_slope(series):
    """Наклон Сена — робастная (медианная) оценка скорости тренда.
    Возвращает: slope (наклон за 1 шаг), intercept (медианный)."""
    x = np.asarray(series)
    n = len(x)
    
    # Все попарные наклоны
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            if j != i:
                slopes.append((x[j] - x[i]) / (j - i))
    
    slope = np.median(slopes)
    
    # Медианный intercept: median(x[i] - slope * i)
    intercepts = [x[i] - slope * i for i in range(n)]
    intercept = np.median(intercepts)
    
    return slope, intercept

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
    print("ЭТАП 2: РАСЧЕТ ТРЕНДОВ (Mann-Kendall + Sen's slope)")
    print("="*60)
    
    # --- Тренд уровня воды ---
    s_w, z_w, p_mk_w, trend_dir_w = mann_kendall_test(df_clean['water_level_smooth'].values)
    slope_w, intercept_w = sens_slope(df_clean['water_level_smooth'].values)
    trend_w_year = slope_w * 365  # пересчёт в м/год
    
    # --- Тренд температуры ---
    s_t, z_t, p_mk_t, trend_dir_t = mann_kendall_test(df_clean['temp_smooth'].values)
    slope_t, intercept_t = sens_slope(df_clean['temp_smooth'].values)
    trend_t_year = slope_t * 365  # пересчёт в °C/год
    
    # Линейная регрессия для построения линий тренда на графиках
    n_clean = len(df_clean)
    x_trend = np.arange(n_clean)
    trend_line_w = intercept_w + slope_w * x_trend
    trend_line_t = intercept_t + slope_t * x_trend
    
    print("--- ВЫВОДЫ ДЛЯ СТАТЬИ (ТРЕНДЫ) ---")
    print(f"  Метод: непараметрический тест Манна-Кендалла, наклон Сена")
    print()
    
    print(f"1. Динамика уровня воды: {trend_w_year:.3f} м/год")
    print(f"   Mann-Kendall: S={s_w}, z={z_w:.3f}, p-value={p_mk_w:.4f}, тренд: {trend_dir_w}")
    if p_mk_w < 0.05:
        dir_w = "снижения" if slope_w < 0 else "повышения"
        print(f"   Формулировка: За исследуемый период выявлен статистически значимый тренд {dir_w} уровня воды (тест Манна-Кендалла, p={p_mk_w:.4f}) со скоростью {abs(trend_w_year):.2f} м/год (наклон Сена).")
    else:
        print("   Формулировка: Статистически значимого многолетнего тренда уровня воды не выявлено (тест Манна-Кендалла), преобладают сезонные колебания.")
    print()
    
    print(f"2. Динамика температуры воздуха: {trend_t_year:.3f} °C/год")
    print(f"   Mann-Kendall: S={s_t}, z={z_t:.3f}, p-value={p_mk_t:.4f}, тренд: {trend_dir_t}")
    if p_mk_t < 0.05:
        dir_t = "снижения" if slope_t < 0 else "повышения"
        print(f"   Формулировка: За исследуемый период выявлен статистически значимый тренд {dir_t} температуры воздуха (тест Манна-Кендалла, p={p_mk_t:.4f}) со скоростью {abs(trend_t_year):.2f} °C/год (наклон Сена).")
    else:
        print(f"   Формулировка: Статистически значимого многолетнего тренда температуры воздуха не выявлено (тест Манна-Кендалла, p={p_mk_t:.4f}).")

    print("="*60)
    print("ЭТАП 3: КОРРЕЛЯЦИОННЫЙ АНАЛИЗ С ЛАГОМ (по детрендированным данным)")
    print("="*60)
    
    # Детрендирование: удаляем линейный тренд, оставляем остатки
    # Это исключает завышение корреляции из-за общего тренда
    df_clean['temp_detrended'] = df_clean['temp_smooth'].values - (intercept_t + slope_t * x_trend)
    df_clean['water_detrended'] = df_clean['water_level_smooth'].values - (intercept_w + slope_w * x_trend)
    # SPI уже стандартизирован, но для консистентности детрендируем и его
    s_spi, z_spi, p_spi, _ = mann_kendall_test(df_clean['SPI_30'].values)
    slope_spi, intercept_spi = sens_slope(df_clean['SPI_30'].values)
    df_clean['spi_detrended'] = df_clean['SPI_30'].values - (intercept_spi + slope_spi * x_trend)
    
    print(f"  Примечание: корреляция рассчитана по детрендированным рядам")
    print(f"  (линейный тренд удалён методом наклона Сена для исключения ложных связей)")
    print()
    
    max_lag = 90 # Ищем задержку до 3 месяцев
    lags = np.arange(0, max_lag)
    corr_temp = []
    corr_spi = []
    
    for lag in lags:
        shifted_temp = df_clean['temp_detrended'].shift(lag)
        shifted_spi = df_clean['spi_detrended'].shift(lag)
        
        # Для температуры
        valid_t = shifted_temp.notna()
        if valid_t.sum() > 30:
            r_t, _ = stats.pearsonr(shifted_temp[valid_t], df_clean['water_detrended'][valid_t])
            corr_temp.append(r_t)
        else:
            corr_temp.append(0)
            
        # Для индекса засушливости SPI
        valid_s = shifted_spi.notna()
        if valid_s.sum() > 30:
            r_s, _ = stats.pearsonr(shifted_spi[valid_s], df_clean['water_detrended'][valid_s])
            corr_spi.append(r_s)
        else:
            corr_spi.append(0)
            
    best_lag_temp = lags[np.argmax(np.abs(corr_temp))]
    best_r_temp = corr_temp[best_lag_temp]
    
    best_lag_spi = lags[np.argmax(np.abs(corr_spi))]
    best_r_spi = corr_spi[best_lag_spi]
    
    print("--- ВЫВОДЫ ДЛЯ СТАТЬИ (КОРРЕЛЯЦИЯ) ---")
    print(f"1. Максимальная корреляция уровня воды с ТЕМПЕРАТУРОЙ: r = {best_r_temp:.2f} при лаге {best_lag_temp} дней.")
    print(f"   Формулировка: Кросс-корреляционный анализ по детрендированным рядам показал, что реакция уровня воды на изменение температуры происходит с задержкой в {best_lag_temp} дней (r={best_r_temp:.2f}), что указывает на термический фактор таяния.")
    
    print(f"2. Максимальная корреляция уровня воды с ИНДЕКСОМ SPI-30: r = {best_r_spi:.2f} при лаге {best_lag_spi} дней.")
    print(f"   Формулировка: Влияние атмосферных осадков (индекс SPI-30) на уровень водохранилища проявляется с задержкой около {best_lag_spi} дней (r={best_r_spi:.2f}). Это характеризует время добегания дождевого стока до чаши водохранилища.")

    print("\n" + "="*60)
    print("ЭТАП 4: ГЕНЕРАЦИЯ ГРАФИКОВ ДЛЯ СТАТЬИ")
    print("="*60)
    
    # --- График 1: Динамика уровня и температуры + линии трендов ---
    fig, ax1 = plt.subplots(figsize=(12, 8))
    
    color1 = '#1f77b4'
    ax1.set_xlabel('Дата', fontweight='bold')
    ax1.set_ylabel('Уровень воды (м)', color=color1, fontweight='bold')
    ax1.plot(df.index, df['water_level_smooth'], color=color1, linewidth=2, label='Уровень воды (интерполированный)')
    ax1.scatter(df.index, df['water_level'], color='navy', s=20, zorder=5, label='Спутниковые измерения')
    # Линия тренда уровня воды (наклон Сена)
    ax1.plot(df_clean.index, trend_line_w, color='darkblue', linewidth=2, linestyle='--',
             label=f'Тренд уровня: {trend_w_year:+.2f} м/год', zorder=4)
    ax1.tick_params(axis='y', labelcolor=color1)
    
    ax2 = ax1.twinx()  
    color2 = '#d62728'
    ax2.set_ylabel('Температура (°C)', color=color2, fontweight='bold')  
    ax2.plot(df.index, df['temp_smooth'], color=color2, alpha=0.5, label='Температура воздуха')
    # Линия тренда температуры (наклон Сена)
    ax2.plot(df_clean.index, trend_line_t, color='darkred', linewidth=2, linestyle='--',
             label=f'Тренд темп.: {trend_t_year:+.2f} °C/год', zorder=4)
    ax2.tick_params(axis='y', labelcolor=color2)
    
    # Добавляем легенду вниз под график
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2,
              loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=3,
              frameon=True, shadow=False, fontsize=9)
    
    plt.title('Совмещенный график динамики уровня воды и температуры воздуха', pad=15)
    plt.tight_layout()
    plt.savefig('fig_1_dynamics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Создан график: fig_1_dynamics.png")

    # --- График 2: Кросс-корреляция ---
    plt.figure(figsize=(10, 7))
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
    plt.legend(loc='upper left')
    plt.tight_layout()
    plt.savefig('fig_2_cross_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Создан график: fig_2_cross_correlation.png")

    # --- График 3: Динамика индекса SPI и уровня воды ---
    fig, ax1 = plt.subplots(figsize=(12, 8))
    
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
    
    # Добавляем легенду вниз под график
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2,
              loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=3,
              frameon=True, shadow=False, fontsize=9)
    
    plt.title('Динамика уровня воды на фоне периодов засухи/увлажнения (SPI-30)', pad=15)
    plt.tight_layout()
    plt.savefig('fig_3_spi_dynamics.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Создан график: fig_3_spi_dynamics.png")

if __name__ == "__main__":
    main()
