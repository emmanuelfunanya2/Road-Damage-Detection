/* ==========================================================================
   Real-Time Road Damage Detection and Classification Using Deep Learning
   Theme: Deep Carbon Asphalt 3D Perspective Road Canvas (No Navy Blue)
   ========================================================================== */

document.addEventListener("DOMContentLoaded", function () {
  initRoadGridCanvas();
  initAutoDismissAlerts();
});

function initRoadGridCanvas() {
  const canvas = document.getElementById("road-grid-canvas");
  if (!canvas) return;

  const ctx = canvas.getContext("2d");
  let width = (canvas.width = window.innerWidth);
  let height = (canvas.height = window.innerHeight);

  window.addEventListener("resize", () => {
    width = canvas.width = window.innerWidth;
    height = canvas.height = window.innerHeight;
  });

  let speedOffset = 0;
  const horizonY = height * 0.44;

  // Floating ambient carbon/emerald particles
  const particles = [];
  for (let i = 0; i < 40; i++) {
    particles.push({
      x: Math.random() * width,
      y: Math.random() * height,
      size: Math.random() * 2 + 0.8,
      speedY: Math.random() * 0.4 + 0.2,
      opacity: Math.random() * 0.5 + 0.2,
    });
  }

  function draw() {
    ctx.clearRect(0, 0, width, height);

    // Deep Cyber Purple / Violet Obsidian Gradient
    const grad = ctx.createLinearGradient(0, 0, 0, height);
    grad.addColorStop(0, "#080410");
    grad.addColorStop(0.44, "#140a24");
    grad.addColorStop(1, "#0d0618");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);

    // Vanishing Point
    const vpX = width / 2;
    const vpY = horizonY;

    ctx.save();
    ctx.lineWidth = 1.2;

    // Perspective Longitude Road Lines (Vibrant Purple & Electric Violet)
    for (let i = -14; i <= 14; i++) {
      const bottomX = vpX + i * (width / 16);
      const alpha = Math.max(0.06, 0.28 - Math.abs(i) * 0.012);
      ctx.strokeStyle = `rgba(168, 85, 247, ${alpha})`;

      ctx.beginPath();
      ctx.moveTo(vpX, vpY);
      ctx.lineTo(bottomX, height);
      ctx.stroke();
    }

    // Moving Latitude Transversal Grid Lines (Glowing Magenta / Fuchsia)
    speedOffset = (speedOffset + 0.65) % 40;
    for (let y = 0; y < 22; y++) {
      const progress = (y * 25 + speedOffset) / 550;
      const currentY = vpY + Math.pow(progress, 2.2) * (height - vpY);
      if (currentY > height) continue;

      const alpha = Math.min(0.24, progress * 0.32);
      ctx.strokeStyle = `rgba(217, 70, 239, ${alpha})`;
      ctx.beginPath();
      ctx.moveTo(0, currentY);
      ctx.lineTo(width, currentY);
      ctx.stroke();
    }

    // Central Road Amber/Gold Divider with Violet Halo
    const dashLength = 32;
    const dashSpacing = 28;
    const dashOffset = (Date.now() / 24) % (dashLength + dashSpacing);

    ctx.lineWidth = 3.5;
    ctx.strokeStyle = "rgba(251, 191, 36, 0.65)"; // Glowing Road Gold
    ctx.setLineDash([dashLength, dashSpacing]);
    ctx.lineDashOffset = -dashOffset;

    ctx.beginPath();
    ctx.moveTo(vpX, vpY);
    ctx.lineTo(vpX, height);
    ctx.stroke();
    ctx.setLineDash([]);

    // Ambient floating lavender & violet particles
    for (const p of particles) {
      p.y -= p.speedY;
      if (p.y < 0) p.y = height;
      ctx.fillStyle = `rgba(217, 70, 239, ${p.opacity * 0.75})`;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
    requestAnimationFrame(draw);
  }

  draw();
}

function initAutoDismissAlerts() {
  setTimeout(() => {
    const alerts = document.querySelectorAll(".alert-dismissible");
    alerts.forEach((alert) => {
      alert.classList.add("fade");
      setTimeout(() => alert.remove(), 400);
    });
  }, 4500);
}
