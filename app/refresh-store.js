// Retire the old browser token vault without reading any credentials.
if ("indexedDB" in window) {
  const removal = indexedDB.deleteDatabase("NFLGamePredictorModel.refresh");
  removal.onblocked = () => console.warn("Close older dashboard tabs to finish clearing saved refresh credentials.");
}

// A cross-site POST opens the separate owner origin. It never carries a GitHub credential.
const owner = document.querySelector("#refresh-store").dataset.owner;
if (owner) document.addEventListener("click", event => {
  const link = event.target.closest("a");
  if (!event.isTrusted || window !== top || !link || link.href !== owner + "/launch") return;
  event.preventDefault();
  const form = document.createElement("form");
  form.method = "post";
  form.action = link.href;
  form.target = "_blank";
  form.rel = "noopener";
  document.body.append(form);
  form.submit();
  form.remove();
}, true);
