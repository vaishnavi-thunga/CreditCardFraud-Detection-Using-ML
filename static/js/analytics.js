// ==========================================
// FRAUD ANALYTICS CHARTS
// ==========================================

document.addEventListener("DOMContentLoaded", function () {

    const dataElement = document.getElementById(
        "fa-chart-data"
    );

    if (!dataElement) {
        return;
    }

    if (typeof Chart === "undefined") {

        document.querySelectorAll(".fa-chart").forEach(
            function (container) {

                container.textContent =
                    "Charts unavailable. Check your internet connection.";

            }
        );

        return;
    }

    const data = JSON.parse(
        dataElement.textContent
    );

    const colors = {

        genuine: "#22c55e",

        fraud: "#ef4444",

        skipped: "#64748b",

        blue: "#38bdf8",

        text: "#e2e8f0",

        grid: "#243b55"

    };

    Chart.defaults.color = colors.text;

    Chart.defaults.font.family =
        "Arial, sans-serif";


    // ======================================
    // TRANSACTION DISTRIBUTION
    // ======================================

    const distributionCanvas =
        document.getElementById("fa-distribution");

    if (distributionCanvas && data.distribution) {

        new Chart(distributionCanvas, {

            type: "doughnut",

            data: {

                labels: [
                    "Genuine",
                    "Suspicious",
                    "Skipped"
                ],

                datasets: [{

                    data: [

                        data.distribution.genuine,

                        data.distribution.fraud,

                        data.distribution.skipped

                    ],

                    backgroundColor: [

                        colors.genuine,

                        colors.fraud,

                        colors.skipped

                    ],

                    borderColor: "#10243c",

                    borderWidth: 3,

                    hoverOffset: 10

                }]

            },

            options: {

                responsive: true,

                maintainAspectRatio: false,

                cutout: "65%",

                plugins: {

                    legend: {

                        position: "bottom",

                        labels: {

                            padding: 20,

                            usePointStyle: true

                        }

                    }

                }

            }

        });

    }


    // ======================================
    // REUSABLE BAR CHART FUNCTION
    // ======================================

    function createBarChart(
        canvasId,
        labels,
        values,
        barColor,
        axisTitle
    ) {

        const canvas =
            document.getElementById(canvasId);

        if (!canvas) {
            return;
        }

        new Chart(canvas, {

            type: "bar",

            data: {

                labels: labels,

                datasets: [{

                    data: values,

                    backgroundColor: barColor,

                    borderRadius: 6,

                    maxBarThickness: 65

                }]

            },

            options: {

                responsive: true,

                maintainAspectRatio: false,

                plugins: {

                    legend: {
                        display: false
                    }

                },

                scales: {

                    x: {

                        grid: {
                            display: false
                        },

                        ticks: {
                            color: colors.text
                        }

                    },

                    y: {

                        beginAtZero: true,

                        title: {

                            display: true,

                            text: axisTitle

                        },

                        grid: {
                            color: colors.grid
                        },

                        ticks: {
                            color: colors.text
                        }

                    }

                }

            }

        });

    }


    // ======================================
    // TRANSACTION AMOUNT DISTRIBUTION
    // ======================================

    if (data.amount_distribution) {

        createBarChart(

            "fa-genuine",

            data.amount_distribution.labels,

            data.amount_distribution.genuine,

            colors.genuine,

            "Number of Transactions"

        );

        createBarChart(

            "fa-fraud",

            data.amount_distribution.labels,

            data.amount_distribution.fraud,

            colors.fraud,

            "Number of Transactions"

        );

    }


    // ======================================
    // AVERAGE TRANSACTION AMOUNTS
    // ======================================

    if (data.average_amounts) {

        createBarChart(

            "fa-average",

            ["Genuine", "Suspicious"],

            [

                data.average_amounts.genuine,

                data.average_amounts.fraud

            ],

            [

                colors.genuine,

                colors.fraud

            ],

            "Average Transaction Amount"

        );

    }

});


// ==========================================
// DOWNLOAD CHART AS PNG
// ==========================================

function downloadAnalyticsChart(canvasId) {

    const canvas =
        document.getElementById(canvasId);

    if (!canvas) {
        return;
    }

    if (typeof Chart === "undefined") {
        return;
    }

    if (!Chart.getChart(canvas)) {
        return;
    }

    const exportCanvas =
        document.createElement("canvas");

    exportCanvas.width = canvas.width;

    exportCanvas.height = canvas.height;

    const context =
        exportCanvas.getContext("2d");

    // Add background for exported image

    context.fillStyle = "#10243c";

    context.fillRect(

        0,

        0,

        exportCanvas.width,

        exportCanvas.height

    );

    context.drawImage(canvas, 0, 0);

    const link =
        document.createElement("a");

    link.download = canvasId + ".png";

    link.href = exportCanvas.toDataURL(
        "image/png"
    );

    link.click();

}