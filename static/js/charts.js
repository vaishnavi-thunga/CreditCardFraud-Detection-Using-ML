document.addEventListener("DOMContentLoaded", function () {

    if (typeof Chart === "undefined") {

        document.querySelectorAll(".chart-wrapper")
            .forEach(wrapper => {

                wrapper.textContent =
                    "Charts unavailable. Check your internet connection.";

            });

        return;
    }

    const chartElement = document.getElementById(
        "fraud-chart-data"
    );

    const comparisonElement = document.getElementById(
        "comparison-chart-data"
    );

    const chartData = chartElement
        ? JSON.parse(chartElement.textContent)
        : [];

    const comparisonData = comparisonElement
        ? JSON.parse(comparisonElement.textContent)
        : [];


    // Chart Colors

    const colors = {

        genuine: "#22c55e",

        fraud: "#ef4444",

        skipped: "#64748b",

        primary: "#38bdf8",

        purple: "#a78bfa",

        text: "#e2e8f0",

        grid: "rgba(148, 163, 184, 0.15)"

    };

    Chart.defaults.color = colors.text;

    Chart.defaults.font.family = "Arial, sans-serif";


    // Common Bar Chart Settings

    function barOptions(percentage = false) {

        return {

            responsive: true,

            maintainAspectRatio: false,

            animation: {
                duration: 1000
            },

            plugins: {

                legend: {
                    position: "bottom"
                }

            },

            scales: {

                x: {

                    grid: {
                        display: false
                    }

                },

                y: {

                    beginAtZero: true,

                    max: percentage ? 100 : undefined,

                    grid: {
                        color: colors.grid
                    },

                    ticks: {

                        callback: function(value) {

                            return value.toLocaleString()
                                + (percentage ? "%" : "");

                        }

                    }

                }

            }

        };

    }


    // Individual Algorithm Charts

    chartData.forEach(result => {

        const distributionCanvas =
            document.getElementById(
                `distribution-${result.id}`
            );

        const classificationCanvas =
            document.getElementById(
                `classification-${result.id}`
            );

        const labels = [

            "Genuine",

            "Suspicious",

            "Skipped"

        ];

        const values = [

            result.genuine,

            result.fraud,

            result.skipped

        ];

        const backgroundColors = [

            colors.genuine,

            colors.fraud,

            colors.skipped

        ];


        // Doughnut Chart

        if (distributionCanvas) {

            new Chart(distributionCanvas, {

                type: "doughnut",

                data: {

                    labels: labels,

                    datasets: [{

                        data: values,

                        backgroundColor: backgroundColors,

                        borderColor: "#071426",

                        borderWidth: 2,

                        hoverOffset: 10

                    }]

                },

                options: {

                    responsive: true,

                    maintainAspectRatio: false,

                    cutout: "65%",

                    plugins: {

                        legend: {

                            position: "bottom"

                        },

                        tooltip: {

                            callbacks: {

                                label: function(context) {

                                    const total =
                                        context.dataset.data.reduce(
                                            (a, b) => a + b, 0
                                        );

                                    const value = context.raw;

                                    const percentage = total
                                        ? (value / total * 100).toFixed(2)
                                        : "0.00";

                                    return `${context.label}: ${
                                        value.toLocaleString()
                                    } (${percentage}%)`;

                                }

                            }

                        }

                    }

                }

            });

        }


        // Classification Bar Graph

        if (classificationCanvas) {

            new Chart(classificationCanvas, {

                type: "bar",

                data: {

                    labels: labels,

                    datasets: [{

                        label: "Transactions",

                        data: values,

                        backgroundColor: backgroundColors,

                        borderRadius: 6,

                        maxBarThickness: 65

                    }]

                },

                options: barOptions()

            });

        }

    });


    // Algorithm Comparison

    const comparisonCanvas =
        document.getElementById("comparisonChart");

    if (comparisonCanvas && comparisonData.length) {

        new Chart(comparisonCanvas, {

            type: "bar",

            data: {

                labels: comparisonData.map(
                    item => item.algorithm
                ),

                datasets: [

                    {

                        label: "Genuine",

                        data: comparisonData.map(
                            item => item.genuine
                        ),

                        backgroundColor: colors.genuine,

                        borderRadius: 5

                    },

                    {

                        label: "Suspicious",

                        data: comparisonData.map(
                            item => item.fraud
                        ),

                        backgroundColor: colors.fraud,

                        borderRadius: 5

                    },

                    {

                        label: "Skipped",

                        data: comparisonData.map(
                            item => item.skipped
                        ),

                        backgroundColor: colors.skipped,

                        borderRadius: 5

                    }

                ]

            },

            options: barOptions()

        });

    }


    // Flagged Rate Comparison

    const fraudRateCanvas =
        document.getElementById("fraudRateChart");

    if (fraudRateCanvas && comparisonData.length) {

        new Chart(fraudRateCanvas, {

            type: "bar",

            data: {

                labels: comparisonData.map(
                    item => item.algorithm
                ),

                datasets: [{

                    label: "Flagged Rate (%)",

                    data: comparisonData.map(
                        item => item.genuine + item.fraud > 0
                            ? item.fraud_rate
                            : null
                    ),

                    backgroundColor: [

                        colors.primary,

                        colors.purple

                    ],

                    borderRadius: 6,

                    maxBarThickness: 70

                }]

            },

            options: barOptions(true)

        });

    }

});


// Download Chart as PNG

function downloadChart(chartId) {

    if (typeof Chart === "undefined") {

        alert("Chart.js is unavailable.");

        return;

    }

    const canvas = document.getElementById(chartId);

    if (!canvas || !Chart.getChart(canvas)) {

        alert("Chart is unavailable.");

        return;

    }

    const exportCanvas = document.createElement("canvas");

    exportCanvas.width = canvas.width;

    exportCanvas.height = canvas.height;

    const context = exportCanvas.getContext("2d");

    context.fillStyle = "#10243c";

    context.fillRect(
        0,
        0,
        exportCanvas.width,
        exportCanvas.height
    );

    context.drawImage(canvas, 0, 0);

    const link = document.createElement("a");

    link.href = exportCanvas.toDataURL("image/png");

    link.download = chartId + ".png";

    link.click();

}