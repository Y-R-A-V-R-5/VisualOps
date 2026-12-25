// Theme switch, section tabs and the upload preview.
const root = document.documentElement;
document.getElementById("theme")?.addEventListener("click", () => {
  const next = root.dataset.theme === "dark" ? "light" : "dark";
  root.dataset.theme = next;
  try { localStorage.setItem("theme", next); } catch {}
});

// Turn each .tabs link list into tabs, so only one section shows at a time.
document.querySelectorAll(".tabs").forEach((bar) => {
  const main = !bar.classList.contains("sub"); // only the main bar follows the address
  const links = [...bar.querySelectorAll("a")];
  const panels = links.map((a) => document.querySelector(a.getAttribute("href")));
  bar.setAttribute("role", "tablist");
  const buttons = links.map((a, i) => {
    const b = Object.assign(document.createElement("button"), { type: "button", textContent: a.textContent });
    b.setAttribute("role", "tab");
    panels[i].setAttribute("role", "tabpanel");
    b.addEventListener("click", () => show(i, main));
    a.replaceWith(b);
    return b;
  });
  function show(index, remember) {
    panels.forEach((p, i) => { p.hidden = i !== index; buttons[i].setAttribute("aria-selected", i === index); });
    if (remember) history.replaceState(null, "", `#${panels[index].id}`);
  }
  bar.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = (buttons.indexOf(document.activeElement) + step + buttons.length) % buttons.length;
    show(next, main);
    buttons[next].focus();
  });
  const fromHash = () => (main ? Math.max(panels.findIndex((p) => `#${p.id}` === location.hash), 0) : 0);
  show(fromHash(), false);
  if (main) addEventListener("hashchange", () => show(fromHash(), false));
});

const drop = document.querySelector(".drop");
if (drop) {
  const input = drop.querySelector("input");
  const preview = drop.querySelector("img");
  const showPreview = () => {
    if (!input.files[0]) return;
    preview.src = URL.createObjectURL(input.files[0]);
    preview.hidden = false;
  };
  input.addEventListener("change", showPreview);
  ["dragover", "dragleave", "drop"].forEach((type) => drop.addEventListener(type, (e) => {
    e.preventDefault();
    drop.classList.toggle("over", type === "dragover");
    if (type === "drop") { input.files = e.dataTransfer.files; showPreview(); }
  }));
}
