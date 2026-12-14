document.addEventListener('DOMContentLoaded', () => {
    const config = { responsive: true, displayModeBar: false };

    const CHART_KEY_BY_ID = {
        'chart-dept-attr': 'dept_attr',
        'chart-age-attr': 'age_attr',
        'chart-ot-attr': 'ot_attr',
        'chart-trend': 'trend',
        'chart-heatmap': 'heatmap',
        'chart-model-comp': 'model_comp',
        'chart-top-drivers': 'top_drivers',
        'chart-salary': 'salary',
        'chart-wlb': 'wlb',
        'chart-promo': 'promo'
    };

    let chartPayloads = null;
    const renderedCharts = new Set();

    const renderChartsInPane = (paneEl) => {
        if (!paneEl || !chartPayloads) return;
        const chartEls = paneEl.querySelectorAll('[id^="chart-"]');
        chartEls.forEach(el => {
            const key = CHART_KEY_BY_ID[el.id];
            if (!key) return;

            if (renderedCharts.has(el.id)) {
                if (typeof Plotly !== 'undefined') {
                    Plotly.Plots.resize(el);
                }
                return;
            }

            const chartData = chartPayloads[key];
            if (!chartData) {
                el.innerHTML = `<div style="color: var(--text-secondary); padding: 20px; text-align: center;">No Data Available</div>`;
                return;
            }

            try {
                const fig = JSON.parse(chartData);
                el.innerHTML = '';
                Plotly.newPlot(el, fig.data, fig.layout || {}, config);
                renderedCharts.add(el.id);
            } catch (err) {
                console.error(`Failed to render ${el.id}:`, err);
                el.innerHTML = `<div style="color: var(--danger); padding: 20px; text-align: center;">Failed to render chart</div>`;
            }
        });
    };

    // Tab Switching Logic
    const navBtns = document.querySelectorAll('.nav-btn');
    const tabPanes = document.querySelectorAll('.tab-pane');

    navBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetId = btn.getAttribute('data-target');
            const targetPane = document.getElementById(targetId);

            navBtns.forEach(b => b.classList.remove('active'));
            tabPanes.forEach(p => p.classList.remove('active'));

            btn.classList.add('active');
            if (targetPane) {
                targetPane.classList.add('active');
                requestAnimationFrame(() => {
                    renderChartsInPane(targetPane);
                    window.dispatchEvent(new Event('resize'));
                });
            }
        });
    });

    window.addEventListener('resize', () => {
        const activePane = document.querySelector('.tab-pane.active');
        if (activePane && typeof Plotly !== 'undefined') {
            activePane.querySelectorAll('[id^="chart-"]').forEach(el => {
                if (renderedCharts.has(el.id)) {
                    Plotly.Plots.resize(el);
                }
            });
        }
    });

    // Fetch Charts
    fetch('/api/charts')
        .then(response => {
            if (!response.ok) throw new Error('Network response was not ok');
            return response.json();
        })
        .then(data => {
            if (data.error) throw new Error(data.error);

            // KPIs
            document.getElementById('kpi-headcount').innerText = data.kpis.total_emp.toLocaleString();
            document.getElementById('kpi-turnover').innerText = data.kpis.attr_rate + '%';
            document.getElementById('kpi-retention').innerText = data.kpis.ret_rate + '%';
            document.getElementById('kpi-salary').innerText = '$' + data.kpis.avg_sal.toLocaleString();
            document.getElementById('kpi-sat').innerText = data.kpis.avg_sat + ' / 4.0';
            document.getElementById('kpi-risk').innerText = data.kpis.high_risk;

            chartPayloads = data.charts;
            const activePane = document.querySelector('.tab-pane.active');
            requestAnimationFrame(() => renderChartsInPane(activePane));
        })
        .catch(error => {
            console.error('Error fetching dashboard data:', error);
            document.querySelectorAll('.skeleton-chart').forEach(el => {
                el.parentElement.innerHTML = `<div style="color: var(--danger); padding: 20px; text-align: center;">No Data Available</div>`;
            });
            document.querySelectorAll('.kpi-value').forEach(el => {
                el.innerText = 'Error';
            });
        });

    // Prediction Form Submission
    const predictForm = document.getElementById('predict-form');
    if (predictForm) {
        predictForm.addEventListener('submit', (e) => {
            e.preventDefault();
            
            const formData = new FormData(predictForm);
            const payload = {};
            formData.forEach((value, key) => { payload[key] = value; });

            const resultDiv = document.getElementById('prediction-result');
            resultDiv.innerHTML = `
                <div style="display:flex; flex-direction:column; align-items:center;">
                    <div class="spinner"></div>
                    <p style="color: var(--text-secondary); margin-top: 15px;">Running XGBoost Inference...</p>
                </div>
            `;
            
            fetch('/api/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            })
            .then(async response => {
                const data = await response.json().catch(() => null);
                if (!data) {
                    throw new Error(`Server returned HTTP ${response.status}`);
                }
                if (!response.ok || data.error) {
                    throw new Error(data.error || `Request failed (${response.status})`);
                }
                return data;
            })
            .then(data => {
                setTimeout(() => {
                    const riskColor = data.prob_leave >= 0.7 ? 'var(--danger)' : (data.prob_leave >= 0.4 ? 'var(--warning)' : 'var(--success)');
                    
                    resultDiv.innerHTML = `
                        <div class="animate-in" style="width: 100%; text-align: center;">
                            <h3 style="color: ${riskColor}; font-size: 1.8rem; margin-bottom: 10px;">${data.status}</h3>
                            <p><strong>Risk Level:</strong> <span class="risk-badge" style="background: ${riskColor}; color: white;">${data.risk_level}</span></p>
                            <p style="color: var(--text-secondary); margin-top: 10px;">Retention Probability: ${(data.prob_stay * 100).toFixed(1)}%</p>
                            <div id="gauge-chart" style="height: 300px; margin-top: 20px;"></div>
                        </div>
                    `;
                    
                    const retentionPct = Number((data.prob_stay * 100).toFixed(1));
                    const gaugeData = [{
                        type: "indicator",
                        mode: "gauge+number",
                        value: retentionPct,
                        number: { suffix: "%" },
                        title: { text: "Retention %", font: { color: "#6B7280" } },
                        gauge: {
                            axis: { range: [0, 100], tickwidth: 1, tickcolor: "#E5E7EB" },
                            bar: { color: "#2563EB" },
                            bgcolor: "#F3F4F6",
                            borderwidth: 0,
                            steps: [
                                { range: [0, 40], color: "rgba(239, 68, 68, 0.2)" },
                                { range: [40, 70], color: "rgba(245, 158, 11, 0.2)" },
                                { range: [70, 100], color: "rgba(16, 185, 129, 0.2)" }
                            ]
                        }
                    }];
                    
                    const layout = { margin: { t: 40, b: 20, l: 20, r: 20 }, paper_bgcolor: "rgba(0,0,0,0)", font: { family: "inherit", color: "#111827" } };
                    
                    Plotly.newPlot('gauge-chart', gaugeData, layout, config);
                }, 300);
            })
            .catch(error => {
                resultDiv.innerHTML = `<p style="color: var(--danger);">Error: ${error.message || error}</p>`;
            });
        });
    }
});
