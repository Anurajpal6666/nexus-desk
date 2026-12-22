/* ==========================================================================
   NEXUS Desk — Simple Live Ticket & Staff Assignment Frontend
   Polls /api/state every 1 second so timers tick down live and humans
   automatically become Available again when a task finishes.
   ========================================================================== */

let appState = {
  tickets: [],
  staff: [],
  departments: [],
  stats: {},
};

let departmentsInitialized = false;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatSeconds(sec) {
  const s = Math.max(0, Number(sec || 0));
  if (s === 0) return "—";
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return m > 0 ? `${m}m ${rem}s` : `${rem}s`;
}

function showFeedback(message, type = "success") {
  const box = document.getElementById("feedbackBox");
  box.textContent = message;
  box.className = `feedback ${type}`;
}

function useExample(text) {
  const el = document.getElementById("ticketText");
  el.value = text;
  el.focus();
}

function switchTab(tabName) {
  document.querySelectorAll(".tab-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
}

function priorityPill(priority) {
  const p = String(priority || "Medium");
  const lower = p.toLowerCase();
  let cls = "pill-amber";
  if (lower === "high" || lower === "critical") cls = "pill-red";
  else if (lower === "low") cls = "pill-green";
  return `<span class="pill ${cls}">${escapeHtml(p)}</span>`;
}

function statusPill(status) {
  const s = String(status || "Open");
  if (s === "Resolved") return `<span class="pill pill-green">Resolved</span>`;
  if (s === "In Progress") return `<span class="pill pill-blue">In Progress</span>`;
  if (s === "Queued") return `<span class="pill pill-amber">Queued (Waiting)</span>`;
  return `<span class="pill pill-gray">${escapeHtml(s)}</span>`;
}

async function fetchState() {
  try {
    const res = await fetch("/api/state");
    if (!res.ok) return;
    appState = await res.json();
    renderAll();
  } catch (err) {
    // Silent retry on next tick
  }
}

function renderAll() {
  const s = appState.stats || {};

  // Header model pill
  const modelPill = document.getElementById("modelStatus");
  if (appState.model_loaded) {
    modelPill.textContent = "ML Model Ready";
    modelPill.className = "pill pill-green";
  } else {
    modelPill.textContent = "ML Model Error";
    modelPill.className = "pill pill-red";
  }

  // Stats
  document.getElementById("statTotal").textContent = s.total_tickets ?? 0;
  document.getElementById("statInProgress").textContent = s.in_progress ?? 0;
  document.getElementById("statQueued").textContent = s.queued ?? 0;
  document.getElementById("statResolved").textContent = s.resolved ?? 0;
  document.getElementById("statStaffFree").textContent = `${s.staff_available ?? 0} / ${s.staff_total ?? 0}`;

  document.getElementById("tabTicketsCount").textContent = s.total_tickets ?? 0;
  document.getElementById("tabStaffCount").textContent = s.staff_total ?? 0;

  if (!departmentsInitialized && appState.departments && appState.departments.length > 0) {
    const filterSel = document.getElementById("staffDeptFilter");
    const addSel = document.getElementById("newStaffDept");
    const opts = appState.departments
      .map((d) => `<option value="${escapeHtml(d)}">${escapeHtml(d)}</option>`)
      .join("");
    filterSel.innerHTML = `<option value="All">All Departments</option>${opts}`;
    addSel.innerHTML = opts;
    departmentsInitialized = true;
  }

  renderTickets();
  renderStaff();
}

function renderTickets() {
  const tbody = document.getElementById("ticketsBody");
  const filter = document.getElementById("ticketStatusFilter").value;

  const list = (appState.tickets || []).filter((t) => {
    if (filter === "All") return true;
    return t.display_status === filter;
  });

  if (list.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" class="empty-cell">No tickets to show.</td></tr>`;
    return;
  }

  tbody.innerHTML = list
    .map((t) => {
      const assigned = t.assigned_staff_name
        ? `<strong>${escapeHtml(t.assigned_staff_name)}</strong>`
        : `<span class="sub-text">Waiting for free staff</span>`;

      let timeDisplay = "—";
      if (t.display_status === "In Progress") {
        timeDisplay = `<span class="timer-text">${formatSeconds(t.remaining_seconds)} left</span>`;
      } else if (t.display_status === "Queued") {
        timeDisplay = `<span class="sub-text">${formatSeconds(t.duration_seconds)} est.</span>`;
      } else if (t.display_status === "Resolved") {
        timeDisplay = `<span class="sub-text">Completed</span>`;
      }

      const doneBtn =
        t.display_status !== "Resolved"
          ? `<button class="btn btn-secondary btn-sm" onclick="completeTicket(${t.ticket_id})">Done Now</button>`
          : "";

      return `
        <tr>
          <td><strong>#${t.ticket_id}</strong></td>
          <td class="problem-text">
            ${escapeHtml(t.problem)}
            <span class="sub-text">${escapeHtml(t.subcategory || "")}</span>
          </td>
          <td>
            <strong>${escapeHtml(t.topic_group || "—")}</strong>
            <span class="sub-text">${escapeHtml(t.display_department)}</span>
          </td>
          <td>${priorityPill(t.priority)}</td>
          <td>${assigned}</td>
          <td>${timeDisplay}</td>
          <td>${statusPill(t.display_status)}</td>
          <td>
            <div class="action-group">
              ${doneBtn}
              <button class="btn-danger-sm" onclick="deleteTicket(${t.ticket_id})">Delete</button>
            </div>
          </td>
        </tr>`;
    })
    .join("");
}

function renderStaff() {
  const tbody = document.getElementById("staffBody");
  const deptFilter = document.getElementById("staffDeptFilter").value;

  const list = (appState.staff || []).filter((s) => {
    if (deptFilter === "All") return true;
    return s.department === deptFilter;
  });

  if (list.length === 0) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-cell">No staff found for this department.</td></tr>`;
    return;
  }

  tbody.innerHTML = list
    .map((s) => {
      const availPill =
        s.status === "Available"
          ? `<span class="pill pill-green">Available</span>`
          : `<span class="pill pill-amber">Busy</span>`;

      const taskCell = s.current_ticket_id
        ? `<strong>Ticket #${s.current_ticket_id}</strong>`
        : `<span class="sub-text">None</span>`;

      const freeIn =
        s.status === "Busy"
          ? `<span class="timer-text">${formatSeconds(s.free_in_seconds)}</span>`
          : `<span class="sub-text">Free now</span>`;

      return `
        <tr>
          <td><strong>${escapeHtml(s.name)}</strong></td>
          <td>${escapeHtml(s.department)}</td>
          <td>${escapeHtml(s.role)}</td>
          <td>${availPill}</td>
          <td>${taskCell}</td>
          <td>${freeIn}</td>
          <td>${s.resolved_count}</td>
        </tr>`;
    })
    .join("");
}

async function submitTicket(event) {
  event.preventDefault();
  const input = document.getElementById("ticketText");
  const duration = document.getElementById("durationSelect").value;
  const btn = document.getElementById("submitBtn");

  const text = input.value.trim();
  if (!text) return;

  btn.disabled = true;
  btn.textContent = "Assigning...";
  try {
    const res = await fetch("/api/tickets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ticket: text, duration_seconds: duration }),
    });
    const data = await res.json();
    if (!res.ok) {
      showFeedback(data.error || "Could not submit ticket.", "error");
      return;
    }
    showFeedback(data.message, "success");
    input.value = "";
    await fetchState();
  } catch (err) {
    showFeedback("Server error while submitting ticket.", "error");
  } finally {
    btn.disabled = false;
    btn.textContent = "Submit & Assign";
  }
}

async function completeTicket(ticketId) {
  try {
    await fetch(`/api/tickets/${ticketId}/complete`, { method: "POST" });
    await fetchState();
  } catch (err) {
    showFeedback("Could not complete ticket.", "error");
  }
}

async function deleteTicket(ticketId) {
  try {
    await fetch(`/api/tickets/${ticketId}`, { method: "DELETE" });
    await fetchState();
  } catch (err) {
    showFeedback("Could not delete ticket.", "error");
  }
}

async function addStaff(event) {
  event.preventDefault();
  const nameEl = document.getElementById("newStaffName");
  const deptEl = document.getElementById("newStaffDept");
  const roleEl = document.getElementById("newStaffRole");

  const res = await fetch("/api/staff", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: nameEl.value.trim(),
      department: deptEl.value,
      role: roleEl.value.trim(),
    }),
  });
  const data = await res.json();
  if (!res.ok) {
    showFeedback(data.error || "Could not add staff member.", "error");
    return;
  }
  nameEl.value = "";
  roleEl.value = "";
  showFeedback(`Added ${data.name} to ${data.department}.`, "success");
  await fetchState();
}

document.addEventListener("DOMContentLoaded", () => {
  fetchState();
  setInterval(fetchState, 1000);
});
