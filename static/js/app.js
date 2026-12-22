/* ==========================================================================
   NEXUS Desk — Lightweight Client Controller
   Local 1-second timer ticking + 5-second server sync.
   ========================================================================== */

let state = {
  tickets: [],
  staff: [],
  departments: [],
  stats: {},
};

let serverOffsetSec = 0;
let activeTicketFilter = "All";
let activeDeptFilter = "All";
let deptsLoaded = false;
let syncing = false;

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function nowSec() {
  return Date.now() / 1000 + serverOffsetSec;
}

function fmtSec(sec) {
  const s = Math.max(0, Math.round(Number(sec || 0)));
  if (s === 0) return "0s";
  const m = Math.floor(s / 60);
  const r = s % 60;
  return m > 0 ? `${m}m ${r}s` : `${r}s`;
}

function initialsOf(name) {
  return String(name || "?")
    .trim()
    .split(/\s+/)
    .slice(0, 2)
    .map((p) => p[0]?.toUpperCase() || "")
    .join("");
}

function showNotice(msg, isError = false) {
  const el = document.getElementById("noticeBar");
  el.textContent = msg;
  el.className = isError ? "notice error" : "notice";
  clearTimeout(showNotice._t);
  showNotice._t = setTimeout(() => el.classList.add("hidden"), 5000);
}

/* Navigation */
function showView(view) {
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  const target = document.getElementById(`view-${view}`);
  if (target) target.classList.add("active");

  document.querySelectorAll(".topnav-link").forEach((b) => {
    b.classList.toggle("active", b.dataset.view === view);
  });
  document.querySelectorAll(".mnav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.mview === view);
  });
}

function openComposer() {
  showView("inbox");
  const panel = document.getElementById("composerPanel");
  panel.classList.remove("hidden");
  document.getElementById("ticketText").focus();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function closeComposer() {
  document.getElementById("composerPanel").classList.add("hidden");
}

function toggleAddStaff() {
  const form = document.getElementById("addStaffForm");
  form.classList.toggle("hidden");
  if (!form.classList.contains("hidden")) {
    document.getElementById("newStaffName").focus();
  }
}

function setTicketFilter(filter) {
  activeTicketFilter = filter;
  document.querySelectorAll(".ftab").forEach((b) => {
    b.classList.toggle("active", b.dataset.filter === filter);
  });
  renderTickets();
}

function setDeptFilter(dept) {
  activeDeptFilter = dept;
  renderDeptTabs();
  renderStaff();
}

/* Data Sync */
async function fetchState() {
  if (syncing) return;
  syncing = true;
  try {
    const res = await fetch("/api/state", { cache: "no-store" });
    if (!res.ok) return;
    const data = await res.json();
    if (data.server_time) {
      serverOffsetSec = data.server_time - Date.now() / 1000;
    }
    state = data;
    renderAll();
  } catch (e) {
    // Retry on next poll
  } finally {
    syncing = false;
  }
}

function renderAll() {
  const s = state.stats || {};

  document.getElementById("navInboxCount").textContent = s.total_tickets ?? 0;
  document.getElementById("navTeamCount").textContent = s.staff_total ?? 0;

  document.getElementById("countAll").textContent = s.total_tickets ?? 0;
  document.getElementById("countActive").textContent = s.in_progress ?? 0;
  document.getElementById("countQueued").textContent = s.queued ?? 0;
  document.getElementById("countResolved").textContent = s.resolved ?? 0;

  document.getElementById("queueSummary").textContent =
    `${s.in_progress ?? 0} active · ${s.queued ?? 0} queued · ${s.staff_available ?? 0} of ${s.staff_total ?? 0} team members available`;

  document.getElementById("teamSummary").textContent =
    `${s.staff_available ?? 0} available · ${s.staff_busy ?? 0} busy across ${(state.departments || []).length} departments`;

  if (!deptsLoaded && state.departments && state.departments.length > 0) {
    document.getElementById("newStaffDept").innerHTML = state.departments
      .map((d) => `<option value="${esc(d)}">${esc(d)}</option>`)
      .join("");
    deptsLoaded = true;
  }

  renderDeptTabs();
  renderTickets();
  renderStaff();
}

function renderDeptTabs() {
  const container = document.getElementById("deptTabs");
  const depts = ["All", ...(state.departments || [])];
  const staff = state.staff || [];

  container.innerHTML = depts
    .map((d) => {
      const members = d === "All" ? staff : staff.filter((m) => m.department === d);
      const free = members.filter((m) => m.status === "Available").length;
      const activeCls = activeDeptFilter === d ? "dtab active" : "dtab";
      const label = d === "All" ? `All (${free}/${members.length})` : `${d} (${free}/${members.length})`;
      return `<button type="button" class="${activeCls}" onclick="setDeptFilter('${esc(d).replace(/'/g, "\\'")}')">${esc(label)}</button>`;
    })
    .join("");
}

function renderTickets() {
  const container = document.getElementById("ticketList");
  const q = (document.getElementById("ticketSearch")?.value || "").trim().toLowerCase();
  const now = nowSec();

  const items = (state.tickets || []).filter((t) => {
    if (activeTicketFilter !== "All" && t.display_status !== activeTicketFilter) return false;
    if (!q) return true;
    return (
      String(t.ticket_id).includes(q) ||
      (t.problem || "").toLowerCase().includes(q) ||
      (t.topic_group || "").toLowerCase().includes(q) ||
      (t.display_department || "").toLowerCase().includes(q) ||
      (t.assigned_staff_name || "").toLowerCase().includes(q)
    );
  });

  if (items.length === 0) {
    container.innerHTML = `<div class="empty-state">No tickets here yet. Click <strong>New Ticket</strong> to create one.</div>`;
    return;
  }

  container.innerHTML = items
    .map((t) => {
      const st = t.display_status;
      const dotCls = st === "In Progress" ? "active" : st === "Queued" ? "queued" : st === "Resolved" ? "resolved" : "";
      const prio = String(t.priority || "Medium");
      const prioCls = prio.toLowerCase() === "high" || prio.toLowerCase() === "critical" ? "high" : prio.toLowerCase() === "low" ? "low" : "medium";

      let metaLine = "Completed";
      let metaLive = false;
      if (st === "In Progress" && t.resolve_at) {
        const rem = Math.max(0, Math.ceil(t.resolve_at - now));
        metaLine = `${fmtSec(rem)} left`;
        metaLive = true;
      } else if (st === "Queued") {
        metaLine = `Queued · ${fmtSec(t.duration_seconds)}`;
      } else if (st !== "Resolved") {
        metaLine = st;
      }

      const doneBtn =
        st !== "Resolved"
          ? `<button type="button" class="text-btn" onclick="completeTicket(${t.ticket_id})">Done</button>`
          : "";

      const reasonText = t.priority_reason ? `<span>·</span><span>${esc(t.priority_reason)}</span>` : "";

      return `
        <div class="row-item">
          <div class="row-main">
            <div class="row-title-line">
              <span class="dot ${dotCls}" aria-hidden="true"></span>
              <span class="row-title">${esc(t.problem)}</span>
            </div>
            <div class="row-sub">
              <span>#${t.ticket_id}</span>
              <span>·</span>
              <span>${esc(t.display_department)}</span>
              <span>·</span>
              <span>${esc(t.topic_group || "General")}</span>
              ${reasonText}
            </div>
          </div>

          <div class="row-right">
            <span class="prio-text ${prioCls}">${esc(prio)}</span>
            <div class="assignee-block">
              <span class="assignee-name">${esc(t.assigned_staff_name || "Unassigned")}</span>
              <span class="assignee-meta ${metaLive ? "live" : ""}" data-t-timer="${t.ticket_id}">${esc(metaLine)}</span>
            </div>
            <div class="row-actions">
              ${doneBtn}
              <button type="button" class="text-btn danger" onclick="deleteTicket(${t.ticket_id})">Remove</button>
            </div>
          </div>
        </div>`;
    })
    .join("");
}

function renderStaff() {
  const container = document.getElementById("staffList");
  const q = (document.getElementById("staffSearch")?.value || "").trim().toLowerCase();
  const now = nowSec();

  const items = (state.staff || []).filter((s) => {
    if (activeDeptFilter !== "All" && s.department !== activeDeptFilter) return false;
    if (!q) return true;
    return (
      (s.name || "").toLowerCase().includes(q) ||
      (s.role || "").toLowerCase().includes(q) ||
      (s.department || "").toLowerCase().includes(q)
    );
  });

  if (items.length === 0) {
    container.innerHTML = `<div class="empty-state">No team members found.</div>`;
    return;
  }

  container.innerHTML = items
    .map((s) => {
      const isBusy = s.status === "Busy";
      const freeSec = isBusy && s.busy_until ? Math.max(0, Math.ceil(s.busy_until - now)) : 0;
      const statusText = isBusy
        ? `Busy · #${s.current_ticket_id} (${fmtSec(freeSec)})`
        : "Available";

      return `
        <div class="row-item">
          <div class="staff-main">
            <span class="initials" aria-hidden="true">${esc(initialsOf(s.name))}</span>
            <div>
              <div class="staff-name">${esc(s.name)}</div>
              <div class="staff-role">${esc(s.role)} · ${esc(s.department)}</div>
            </div>
          </div>

          <div class="row-right">
            <span class="status-label">
              <span class="dot ${isBusy ? "busy" : "free"}"></span>
              <span data-s-timer="${s.staff_id}">${esc(statusText)}</span>
            </span>
            <span class="muted-count">${s.resolved_count} resolved</span>
          </div>
        </div>`;
    })
    .join("");
}

function tickTimers() {
  let expired = false;
  const now = nowSec();

  for (const t of state.tickets || []) {
    if (t.display_status === "In Progress" && t.resolve_at) {
      const rem = Math.max(0, Math.ceil(t.resolve_at - now));
      const el = document.querySelector(`[data-t-timer="${t.ticket_id}"]`);
      if (el) el.textContent = `${fmtSec(rem)} left`;
      if (rem <= 0) expired = true;
    }
  }

  for (const s of state.staff || []) {
    if (s.status === "Busy" && s.busy_until) {
      const rem = Math.max(0, Math.ceil(s.busy_until - now));
      const el = document.querySelector(`[data-s-timer="${s.staff_id}"]`);
      if (el) el.textContent = `Busy · #${s.current_ticket_id} (${fmtSec(rem)})`;
      if (rem <= 0) expired = true;
    }
  }

  if (expired) fetchState();
}

/* Actions */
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
      showNotice(data.error || "Could not create ticket.", true);
      return;
    }
    input.value = "";
    closeComposer();
    showNotice(data.message);
    await fetchState();
  } catch (e) {
    showNotice("Could not reach server.", true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Create & Assign";
  }
}

async function completeTicket(id) {
  await fetch(`/api/tickets/${id}/complete`, { method: "POST" });
  await fetchState();
}

async function deleteTicket(id) {
  await fetch(`/api/tickets/${id}`, { method: "DELETE" });
  await fetchState();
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
    showNotice(data.error || "Could not add member.", true);
    return;
  }
  nameEl.value = "";
  roleEl.value = "";
  document.getElementById("addStaffForm").classList.add("hidden");
  showNotice(`Added ${data.name} to ${data.department}.`);
  await fetchState();
}

document.addEventListener("DOMContentLoaded", () => {
  fetchState();
  setInterval(tickTimers, 1000);
  setInterval(fetchState, 5000);
});
