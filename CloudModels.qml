import QtQuick
import Quickshell
import Quickshell.Io
import qs.Commons as Commons

// Self-contained cloud GPU model service for matias.agents-cloud.
// Watches ~/.local/state/omarchy/cloud-models/{status,list}.json and invokes
// the bundled Python engine/cloud_ai.py and engine/collector_colab.py.
Item {
  id: root
  visible: false

  property int idleStopMinutes: 15
  property int usageRefreshSec: 300

  readonly property string home: Quickshell.env("HOME") || ""
  readonly property string pluginDir: {
    var url = String(Qt.resolvedUrl("."))
    if (url.indexOf("file://") === 0) url = url.slice(7)
    if (url.length > 1 && url[url.length - 1] === "/") url = url.slice(0, -1)
    return url
  }
  readonly property string engineScript: pluginDir + "/engine/cloud_ai.py"
  readonly property string collectorScript: pluginDir + "/engine/collector_colab.py"
  readonly property string runpodCollectorScript: pluginDir + "/engine/collector_runpod.py"

  property var cloudStatus: ({ models: {}, last: null })
  property var cloudRecipes: []
  property var cloudUsage: ({})
  property var cloudModels: cloudStatus && cloudStatus.models ? cloudStatus.models : ({})
  property bool keyLoginBusy: false
  property string keyLoginError: ""

  function providerBalanceText(providerId) {
    var entry = (cloudUsage || {})[String(providerId || "").toLowerCase()]
    if (!entry || typeof entry.remaining !== "number") return ""
    var unit = String(entry.unit || "CU")
    if (unit === "USD") return "$" + Commons.I18n.formatNumber(entry.remaining, 2)
    return Commons.I18n.formatNumber(entry.remaining, 0) + " " + unit
  }

  readonly property var cloudTextModels: {
    var out = []
    var models = cloudModels || {}
    for (var rid in models) {
      var m = models[rid]
      if (!m || typeof m !== "object") continue
      out.push(m)
    }
    return out
  }

  function modelsForProvider(providerId) {
    var pid = String(providerId || "").toLowerCase()
    if (!pid) return []
    var out = []
    var list = cloudTextModels || []
    for (var i = 0; i < list.length; i++) {
      var m = list[i]
      if (m && String(m.provider || "").toLowerCase() === pid) out.push(m)
    }
    return out
  }

  function orphanModels(providersList) {
    var known = {}
    var plist = providersList || []
    for (var i = 0; i < plist.length; i++) {
      var p = plist[i]
      if (p && p.providerId) known[String(p.providerId).toLowerCase()] = true
    }
    var out = []
    var list = cloudTextModels || []
    for (var j = 0; j < list.length; j++) {
      var m = list[j]
      var pid = m ? String(m.provider || "").toLowerCase() : ""
      if (m && !known[pid]) out.push(m)
    }
    return out
  }

  function formatCostRate(rate, unit) {
    if (rate == null) return ""
    var u = String(unit || "CU/h")
    if (u === "USD/h") return "$" + Commons.I18n.formatNumber(rate, 2) + "/h"
    return Commons.I18n.formatNumber(rate, 2) + " " + u
  }

  readonly property var cloudProviders: [
    { id: "colab", name: "Colab", fullName: "Google Colab", iconId: "colab", authMode: "oauth" },
    { id: "runpod", name: "RunPod", fullName: "RunPod", iconId: "runpod", authMode: "apikey" }
  ]

  function providerInfo(providerId) {
    var pid = String(providerId || "").toLowerCase()
    for (var i = 0; i < cloudProviders.length; i++) {
      if (cloudProviders[i].id === pid) return cloudProviders[i]
    }
    return { id: pid, name: pid, fullName: pid, iconId: pid || "colab" }
  }

  function offersForProvider(providerId) {
    var pid = String(providerId || "").toLowerCase()
    var order = { text: 0, image: 1, video: 2, music: 3 }
    var out = []
    var list = cloudRecipes || []
    var added = cloudModels || {}
    for (var i = 0; i < list.length; i++) {
      var r = list[i]
      if (!r) continue
      if (added[r.id]) continue
      if (String(r.provider || "").toLowerCase() === pid) out.push(r)
    }
    out.sort(function(a, b) {
      var ka = order[a.kind || "text"] !== undefined ? order[a.kind || "text"] : 9
      var kb = order[b.kind || "text"] !== undefined ? order[b.kind || "text"] : 9
      if (ka !== kb) return ka - kb
      return String(a.name || "").localeCompare(String(b.name || ""))
    })
    return out
  }

  function offersForProviderByKind(providerId, kind) {
    var all = offersForProvider(providerId)
    var out = []
    for (var i = 0; i < all.length; i++) {
      var k = String(all[i].kind || "text")
      if (kind === "image" ? (k === "image" || k === "video") : k === kind) out.push(all[i])
    }
    return out
  }

  function providerAuthenticated(providerId) {
    var pid = String(providerId || "").toLowerCase()
    var u = (cloudUsage || {})[pid]
    if (u && u.authenticated === true) return true
    var list = cloudRecipes || []
    for (var i = 0; i < list.length; i++) {
      var r = list[i]
      if (r && String(r.provider || "").toLowerCase() === pid && r.available === true) return true
    }
    return false
  }

  function factsForProviderView(item) {
    if (!item) return ""
    var parts = []
    if (item.gpu) parts.push(String(item.gpu))
    if (item.memory_gib != null) parts.push(Commons.I18n.formatNumber(item.memory_gib, 0) + " GB")
    if (item.decode_tok_s != null) parts.push(Commons.I18n.formatNumber(Math.round(item.decode_tok_s), 0) + " tok/s")
    if (item.context != null) parts.push(Commons.I18n.formatNumber(Math.round(Number(item.context) / 1024), 0) + "K")
    if (item.ctx != null && item.context == null) parts.push(Commons.I18n.formatNumber(Math.round(Number(item.ctx) / 1024), 0) + "K")
    if (item.cost_rate != null) parts.push(formatCostRate(item.cost_rate, item.cost_unit))
    return parts.join(" · ")
  }

  readonly property var cloudTextOffers: {
    var out = []
    var list = cloudRecipes || []
    for (var i = 0; i < list.length; i++) {
      var r = list[i]
      if (!r || r.kind !== "text") continue
      out.push(r)
    }
    return out
  }

  readonly property bool hasRunningGpu: {
    var models = cloudModels || {}
    for (var rid in models) {
      var m = models[rid]
      if (m && (m.unit === "active" || m.unit === "activating")) return true
    }
    return false
  }

  property var _lastUnitMap: ({})

  FileView {
    id: statusFile
    path: root.home + "/.local/state/omarchy/cloud-models/status.json"
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: {
      try {
        var parsed = JSON.parse(text())
        if (parsed && typeof parsed === "object") {
          root.cloudStatus = parsed
          var nextUnits = {}
          var models = parsed.models || {}
          var changed = false
          for (var rid in models) {
            var u = String((models[rid] && models[rid].unit) || "inactive")
            nextUnits[rid] = u
            if (root._lastUnitMap[rid] !== undefined && root._lastUnitMap[rid] !== u) {
              changed = true
            }
          }
          root._lastUnitMap = nextUnits
          if (changed) root.refreshUsage(true)
        }
      } catch (e) {}
    }
    onLoadFailed: root.cloudStatus = ({ models: {}, last: null })
  }

  FileView {
    id: listFile
    path: root.home + "/.local/state/omarchy/cloud-models/list.json"
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: {
      try {
        var parsed = JSON.parse(text())
        if (Array.isArray(parsed)) root.cloudRecipes = parsed
      } catch (e) {}
    }
    onLoadFailed: root.cloudRecipes = []
  }

  FileView {
    id: usageFile
    path: root.home + "/.local/state/omarchy/cloud-models/usage.json"
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: {
      try {
        var parsed = JSON.parse(text())
        if (parsed && typeof parsed === "object") root.cloudUsage = parsed
      } catch (e) {}
    }
    onLoadFailed: root.cloudUsage = ({})
  }

  Process {
    id: listRefreshProc
    command: ["python3", root.engineScript, "list", "--json"]
    onExited: {
      listFile.reload()
      statusFile.reload()
    }
  }

  Process {
    id: usageRefreshProc
    property bool forceNext: false
    command: forceNext
      ? ["python3", root.collectorScript, "--write", "--force"]
      : ["python3", root.collectorScript, "--write"]
    onExited: {
      forceNext = false
      root.refreshList()
    }
  }

  Process {
    id: runpodUsageRefreshProc
    property bool forceNext: false
    command: forceNext
      ? ["python3", root.runpodCollectorScript, "--write", "--force"]
      : ["python3", root.runpodCollectorScript, "--write"]
    onExited: {
      forceNext = false
      root.refreshList()
    }
  }

  Process {
    id: keyLoginProc
    property string targetProvider: "runpod"
    property string pendingKey: ""
    property string errBuf: ""
    stdinEnabled: true
    command: ["python3", root.engineScript, "login", targetProvider, "--key-stdin"]
    stderr: SplitParser {
      onRead: function(line) {
        var clean = String(line || "").replace(/^Error:\s*/, "").trim()
        if (clean !== "") keyLoginProc.errBuf = clean
      }
    }
    onRunningChanged: {
      if (running && pendingKey !== "") {
        var k = pendingKey
        pendingKey = ""
        keyLoginProc.write(k + "\n")
      }
    }
    onExited: function(exitCode) {
      root.keyLoginBusy = false
      if (exitCode === 0) {
        root.keyLoginError = ""
        usageFile.reload()
        listFile.reload()
        root.refreshUsage(true)
      } else {
        root.keyLoginError = errBuf !== "" ? errBuf : "Sign-in failed"
      }
      errBuf = ""
    }
  }

  Timer {
    id: usageTimer
    interval: Math.max(60, root.usageRefreshSec) * 1000
    running: true
    repeat: true
    onTriggered: root.refreshUsage(false)
  }

  Component.onCompleted: {
    refreshList()
    refreshUsage(false)
  }

  function refreshList() {
    if (!listRefreshProc.running) listRefreshProc.running = true
  }

  function refreshUsage(force) {
    if (!usageRefreshProc.running) {
      usageRefreshProc.forceNext = !!force
      usageRefreshProc.running = true
    }
    if (!runpodUsageRefreshProc.running) {
      runpodUsageRefreshProc.forceNext = !!force
      runpodUsageRefreshProc.running = true
    }
  }

  function loginWithKey(providerId, apiKey) {
    var key = String(apiKey || "").trim()
    if (key === "" || keyLoginProc.running) return
    keyLoginError = ""
    keyLoginBusy = true
    keyLoginProc.errBuf = ""
    keyLoginProc.targetProvider = String(providerId || "runpod")
    keyLoginProc.pendingKey = key
    keyLoginProc.running = true
  }

  function startModel(recipeId) {
    if (!recipeId) return
    Quickshell.execDetached([
      "python3", root.engineScript, "use", String(recipeId),
      "--detach", "--idle-stop-minutes", String(root.idleStopMinutes)
    ])
  }

  function stopModel(recipeId) {
    if (!recipeId) return
    Quickshell.execDetached(["python3", root.engineScript, "stop", String(recipeId)])
  }

  function removeModel(recipeId) {
    if (!recipeId) return
    Quickshell.execDetached(["python3", root.engineScript, "remove", String(recipeId)])
  }

  function loginProvider(providerId) {
    var pid = String(providerId || "colab")
    var cmd = "python3 " + shellQuote(root.engineScript) + " login " + shellQuote(pid)
    Quickshell.execDetached(["omarchy-launch-floating-terminal-with-presentation", cmd])
  }

  function openLogs(recipeId) {
    var rid = String(recipeId || "")
    if (!rid) return
    var cmd = "python3 " + shellQuote(root.engineScript) + " logs " + shellQuote(rid)
    Quickshell.execDetached(["omarchy-launch-floating-terminal-with-presentation", cmd])
  }

  function launchAgent(recipeId) {
    var rid = String(recipeId || "")
    if (!rid) return
    var m = (cloudModels || {})[rid] || {}
    var kind = String(m.kind || "text")
    if (kind === "image" || kind === "video") {
      Quickshell.execDetached(["fantasi"])
      return
    }
    if (kind === "music") {
      Quickshell.execDetached(["flowtunes"])
      return
    }
    Quickshell.execDetached([
      "omarchy-launch-tui",
      "--app-id=org.omarchy.agent",
      root.pluginDir + "/engine/launch_agent.sh",
      rid
    ])
  }

  function makeWithModel(recipeId, kind) {
    var rid = String(recipeId || "")
    var k = String(kind || "")
    if (!rid || !k) return
    var prompts = {
      theme: "Make me a new Omarchy theme. Ask me what look or inspiration I have in mind, then build it following the omarchy-make-theme skill and switch to it.",
      plugin: "Make me a new Omarchy shell plugin. Ask me what I'd like it to do, then build it following the omarchy-make-plugin skill and enable it.",
      app: "Make me a new app for my Omarchy desktop. Ask me what it should do, then build it following the omarchy-make-app skill and install it so it shows up in the app launcher.",
      game: "Make me a new game for my Omarchy desktop. Ask me what kind of game I'd like, or which game in Game Vibes to keep working on, then build it following the omarchy-make-game skill and open it in Game Vibes."
    }
    var prompt = prompts[k] || ""
    if (!prompt) return
    Quickshell.execDetached([
      "omarchy-launch-tui",
      "--app-id=org.omarchy.agent",
      root.pluginDir + "/engine/launch_agent.sh",
      rid,
      prompt
    ])
  }

  function factsFor(item, omitProvider) {
    if (!item) return ""
    var parts = []
    if (omitProvider) {
      if (item.gpu) parts.push(String(item.gpu))
    } else if (item.provider || item.gpu) {
      var label = String(item.provider || "").toUpperCase()
      if (item.gpu) label = label ? (label + " " + item.gpu) : String(item.gpu)
      parts.push(label)
    }
    if (item.unit === "active" && String(item.cloud || "").toUpperCase() === "COMMUNITY") parts.push("Community")
    if (item.memory_gib != null) parts.push(Commons.I18n.formatNumber(item.memory_gib, 0) + " GB")
    if (item.decode_tok_s != null) parts.push(Commons.I18n.formatNumber(Math.round(item.decode_tok_s), 0) + " tok/s")
    if (item.context != null) parts.push(Commons.I18n.formatNumber(Math.round(Number(item.context) / 1024), 0) + "K")
    if (item.ctx != null && item.context == null) parts.push(Commons.I18n.formatNumber(Math.round(Number(item.ctx) / 1024), 0) + "K")
    if (item.cost_rate != null) parts.push(formatCostRate(item.cost_rate, item.cost_unit))
    return parts.join(" · ")
  }

  function shellQuote(value) {
    return "'" + String(value).replace(/'/g, "'\\''") + "'"
  }
}
