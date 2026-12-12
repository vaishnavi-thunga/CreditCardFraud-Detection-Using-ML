
// ==========================================
// FRAUDGUARD AI - COMMON JAVASCRIPT
// ==========================================

document.addEventListener("DOMContentLoaded", function () {

    // ======================================
    // 1. MOBILE NAVIGATION
    // ======================================

    const menuToggle = document.getElementById(
        "fg-menu-toggle"
    );

    const navMenu = document.getElementById(
        "fg-nav-menu"
    );

    function closeMenu() {

        if (!menuToggle || !navMenu) {
            return;
        }

        navMenu.classList.remove("fg-open");

        menuToggle.classList.remove("fg-open");

        menuToggle.setAttribute(
            "aria-expanded",
            "false"
        );

    }

    if (menuToggle && navMenu) {

        menuToggle.addEventListener(
            "click",
            function () {

                const isOpen = navMenu.classList.toggle(
                    "fg-open"
                );

                menuToggle.classList.toggle(
                    "fg-open",
                    isOpen
                );

                menuToggle.setAttribute(
                    "aria-expanded",
                    String(isOpen)
                );

            }
        );

        // Close menu after selecting a link

        navMenu.querySelectorAll("a").forEach(
            function (link) {

                link.addEventListener(
                    "click",
                    closeMenu
                );

            }
        );

        // Close menu when clicking outside

        document.addEventListener(
            "click",
            function (event) {

                if (
                    !navMenu.contains(event.target)
                    && !menuToggle.contains(event.target)
                ) {

                    closeMenu();

                }

            }
        );

        // Close menu using Escape key

        document.addEventListener(
            "keydown",
            function (event) {

                if (event.key === "Escape") {

                    if (
                        navMenu.classList.contains("fg-open")
                    ) {

                        closeMenu();

                        menuToggle.focus();

                    }

                }

            }
        );

        // Reset mobile menu on desktop

        window.addEventListener(
            "resize",
            function () {

                if (window.innerWidth > 1150) {

                    closeMenu();

                }

            }
        );

    }


    // ======================================
    // 2. SUCCESS AND ERROR NOTIFICATIONS
    // ======================================

    const alerts = document.querySelectorAll(
        ".fg-alert"
    );

    alerts.forEach(function (alert) {

        const closeButton = alert.querySelector(
            ".fg-alert-close"
        );

        if (closeButton) {

            closeButton.addEventListener(
                "click",
                function () {

                    alert.remove();

                }
            );

        }

        // Automatically dismiss success messages
        // Error and warning messages remain visible

        if (alert.classList.contains("success")) {

            setTimeout(function () {

                if (alert.isConnected) {

                    alert.remove();

                }

            }, 7000);

        }

    });


    // ======================================
    // 3. BACK TO TOP BUTTON
    // ======================================

    const backTop = document.getElementById(
        "fg-back-top"
    );

    const reducedMotion = window.matchMedia(
        "(prefers-reduced-motion: reduce)"
    );

    if (backTop) {

        function updateBackTop() {

            backTop.hidden = window.scrollY <= 350;

        }

        window.addEventListener(
            "scroll",
            updateBackTop,
            { passive: true }
        );

        updateBackTop();

        backTop.addEventListener(
            "click",
            function () {

                window.scrollTo({

                    top: 0,

                    behavior: reducedMotion.matches
                        ? "auto"
                        : "smooth"

                });

            }
        );

    }


    // ======================================
    // 4. SCROLL REVEAL ANIMATION
    // ======================================

    const animatedElements =
        document.querySelectorAll(

            ".feature-card, " +
            ".algorithm-card, " +
            ".workflow-step, " +
            ".about-stat"

        );

    if (
        "IntersectionObserver" in window
        && !reducedMotion.matches
    ) {

        const observer = new IntersectionObserver(

            function (entries) {

                entries.forEach(function (entry) {

                    if (entry.isIntersecting) {

                        entry.target.classList.add(
                            "reveal"
                        );

                        observer.unobserve(
                            entry.target
                        );

                    }

                });

            },

            {
                threshold: 0.1
            }

        );

        animatedElements.forEach(
            function (element) {

                observer.observe(element);

            }
        );

    } else {

        animatedElements.forEach(
            function (element) {

                element.classList.add("reveal");

            }
        );

    }

});
