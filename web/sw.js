// Cachea solo la pantalla de la app.  Las llamadas al motor (/leer, /anotar,
// /corpus...) siempre van a la red: una transcripcion vieja seria peor que un
// error, porque el PC es quien lee.
const CACHE = "senasve-v3";
const CAPARAZON = ["/", "/manifest.json", "/icono-192.png", "/icono-512.png",
                   "/icono-1024.png", "/apple-touch-icon.png"];

self.addEventListener("install", evento => {
  evento.waitUntil(
    caches.open(CACHE).then(c => c.addAll(CAPARAZON)).then(() => self.skipWaiting()));
});

self.addEventListener("activate", evento => {
  evento.waitUntil(
    caches.keys()
      .then(claves => Promise.all(
        claves.filter(k => k !== CACHE).map(k => caches.delete(k))))
      .then(() => self.clients.claim()));
});

self.addEventListener("fetch", evento => {
  const url = new URL(evento.request.url);
  if (evento.request.method !== "GET" || url.pathname !== "/") return;
  evento.respondWith(
    fetch(evento.request)
      .then(respuesta => {
        const copia = respuesta.clone();
        caches.open(CACHE).then(c => c.put("/", copia));
        return respuesta;
      })
      .catch(() => caches.match("/"))
  );
});
