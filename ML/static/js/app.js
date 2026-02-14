AOS.init({
    duration: 900,
    easing: "ease-out-quart",
    once: true,
});

const form = document.getElementById("predictForm");
if (form) {
    form.addEventListener("submit", (event) => {
        if (!form.checkValidity()) {
            event.preventDefault();
            event.stopPropagation();
        }
        form.classList.add("was-validated");
    });
}
