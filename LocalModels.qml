import QtQuick
import Quickshell
import Quickshell.Io
import qs.Commons

// Self-contained local model watcher for matias.agents-cloud.
// Follows the files omarchy-models writes under ~/.local/state/omarchy/agent-local/
// directly, keeping full compatibility with Omarchy 4.5 / 4.6+ (Qt 6.12).
Item {
  id: root
  visible: false

  readonly property string home: Quickshell.env("HOME") || ""
  readonly property var units: ["installing", "active", "activating", "inactive", "failed", "deactivating", "removing"]

  property var localModel: ({})

  FileView {
    id: localModelFile
    path: root.home + "/.local/state/omarchy/agent-local/status.json"
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: root.parseLocalModel(text())
  }

  property var localRecipes: []

  FileView {
    id: localRecipesFile
    path: root.home + "/.local/state/omarchy/agent-local/list.json"
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: {
      try {
        var parsed = JSON.parse(text())
        if (Array.isArray(parsed)) root.localRecipes = parsed
      } catch (e) {}
    }
  }

  function refreshLocal() {
    if (!localRefresh.running) localRefresh.running = true
  }

  Process {
    id: localRefresh
    command: ["omarchy-models", "refresh", "--quiet"]
    onExited: {
      localRecipesFile.reload()
      localModelFile.reload()
    }
  }

  property var networkModels: ({})
  property string networkKey: ""
  property bool canShare: false

  FileView {
    id: networkFile
    path: root.home + "/.local/state/omarchy/agent-local/network.json"
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: root.parseNetwork(text())
  }

  property var shareClients: ({})

  FileView {
    id: clientsFile
    path: root.home + "/.local/state/omarchy/agent-local/clients.json"
    watchChanges: true
    printErrors: false
    onFileChanged: reload()
    onLoaded: root.shareClients = root.parseClients(text())
    onLoadFailed: root.shareClients = ({})
  }

  function parseClients(content) {
    try {
      var models = JSON.parse(content).models
      var counts = {}
      if (models && typeof models === "object" && !Array.isArray(models))
        for (var id in models)
          if (Number.isInteger(models[id]) && models[id] > 0) counts[id] = models[id]
      return counts
    } catch (e) {
      return {}
    }
  }

  function refreshNetwork() {
    if (!networkRefresh.running) networkRefresh.running = true
  }

  Process {
    id: networkRefresh
    command: ["omarchy-models", "network", "--write"]
    onExited: networkFile.reload()
  }

  property string pairingId: ""
  property var pairFailures: ({})

  function dismissPairFailure(id) {
    if (!pairFailures[id]) return
    var failures = Object.assign({}, pairFailures)
    delete failures[id]
    pairFailures = failures
  }

  function pair(model) {
    if (pairProcess.running) return
    var id = model.host + "/" + model.recipe
    dismissPairFailure(id)
    pairingId = id
    pairProcess.command = ["bash", "-c", "exec omarchy-models pair \"$1\" \"$2\" 2>&1", "pair", String(model.dns || model.host), String(model.recipe)]
    pairProcess.running = true
  }

  Process {
    id: pairProcess
    stdout: StdioCollector { id: pairOutput; waitForEnd: true }
    onExited: function(exitCode) {
      var id = root.pairingId
      if (exitCode !== 0) {
        var failures = Object.assign({}, root.pairFailures)
        failures[id] = { message: root.errorMessage(pairOutput.text), output: pairOutput.text }
        root.pairFailures = failures
      }
      root.pairingId = ""
      networkFile.reload()
    }
  }

  function errorMessage(output) {
    var lines = String(output || "").split("\n")
    for (var i = lines.length - 1; i >= 0; i--)
      if (lines[i].indexOf("Error: ") === 0) return lines[i].slice(7).trim()
    return ""
  }

  property var settingUp: null
  property var setupFailure: null
  property var setupQueue: []
  property var handingOff: []
  property string setupOutput: ""

  function setUp(recipe) {
    if (!recipe) return
    var setup = { recipe: String(recipe.id), name: recipe.name || String(recipe.id), vendor: recipe.vendor || "", kind: recipe.kind || "text", since_ms: Date.now(), installing: false }
    if (!settingUp) {
      startSetup(setup)
    } else if (setup.recipe !== settingUp.recipe && !setupQueue.some(function(queued) { return queued.recipe === setup.recipe })) {
      setupQueue = setupQueue.concat([setup])
    }
  }

  function startSetup(setup) {
    setupFailure = null
    setupOutput = ""
    settingUp = Object.assign({}, setup, { since_ms: Date.now() })
    setupProcess.command = ["bash", "-c", "exec omarchy-models use --detach \"$1\" 2>&1", "use", setup.recipe]
    setupProcess.running = true
  }

  function unqueueSetup(recipe) {
    setupQueue = setupQueue.filter(function(queued) { return queued.recipe !== recipe })
  }

  function setupLine(line) {
    setupOutput += line + "\n"
    if (settingUp && !settingUp.installing && line.indexOf("Installing ") === 0)
      settingUp = Object.assign({}, settingUp, { installing: true })
  }

  function finishSetup(exitCode) {
    if (exitCode === 0 && settingUp && handingOff.indexOf(settingUp.recipe) < 0)
      handingOff = handingOff.concat([settingUp.recipe])
    else if (exitCode !== 0 && exitCode !== 126 && settingUp)
      setupFailure = Object.assign({}, settingUp, { message: errorMessage(setupOutput) || I18n.t("localModels.setupFailed"), output: setupOutput })
    settingUp = null
    var next = exitCode === 0 ? setupQueue[0] || null : null
    setupQueue = next ? setupQueue.slice(1) : []
    return next
  }

  function dismissSetupFailure() {
    setupFailure = null
  }

  function setupRows() {
    var rows = []
    var row = function(setup, phase) {
      return {
        recipe: setup.recipe, name: setup.name, vendor: setup.vendor, kind: setup.kind, unit: "installing", fits: true,
        since_ms: setup.since_ms, error: phase === "failed" ? setup.message : "", output: phase === "failed" ? setup.output : "",
        panelSetup: true, install: { phase: phase }
      }
    }
    if (settingUp) rows.push(row(settingUp, settingUp.installing ? "dependencies" : "starting"))
    else if (setupFailure) rows.push(row(setupFailure, "failed"))
    for (var i = 0; i < setupQueue.length; i++) rows.push(row(setupQueue[i], "waiting"))
    return rows
  }

  Process {
    id: setupProcess
    stdout: SplitParser { onRead: function(line) { root.setupLine(line) } }
    onExited: function(exitCode) {
      var next = root.finishSetup(exitCode)
      localModelFile.reload()
      root.refreshLocal()
      if (next) root.startSetup(next)
    }
  }

  function parseNetwork(content) {
    try {
      var parsed = JSON.parse(content)
      if (!parsed || typeof parsed.models !== "object" || Array.isArray(parsed.models)) return
      var models = {}
      for (var id in parsed.models) {
        var model = parsed.models[id]
        if (!model || model.id !== id || id !== model.host + "/" + model.recipe) return
        if (root.units.indexOf(model.unit) < 0) return
        models[id] = model
      }
      var key = JSON.stringify(models, function(field, value) { return field === "last_seen_ms" ? undefined : value })
      if (key !== root.networkKey) {
        root.networkKey = key
        root.networkModels = models
      }
      root.canShare = parsed.can_share === true
    } catch (e) {}
  }

  property string sharedModels: ""

  function noteSharedModels(models) {
    var key = Object.keys(models).filter(function(id) { return models[id].shared === true }).sort().join("\n")
    if (key === sharedModels) return
    sharedModels = key
    clientsFile.reload()
  }

  function parseLocalModel(content) {
    try {
      var parsed = JSON.parse(content)
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return
      if (!parsed.models || typeof parsed.models !== "object" || Array.isArray(parsed.models)) return
      for (var id in parsed.models) {
        var model = parsed.models[id]
        if (!model || model.recipe !== id || id === "") return
        if (root.units.indexOf(model.unit) < 0) return
      }
      root.noteSharedModels(parsed.models)
      if (root.handingOff && root.handingOff.length > 0)
        root.handingOff = root.handingOff.filter(function(recipe) { return !parsed.models[recipe] })
      root.localModel = parsed
    } catch (e) {}
  }

  property var modelMemory: ({})

  function readMemory() {
    var models = localModel.models || {}
    var running = Object.keys(models).some(function(id) { return ["active", "activating", "deactivating"].indexOf(models[id].unit) >= 0 })
    if (!running) modelMemory = ({})
    else if (!memoryProcess.running) memoryProcess.running = true
  }

  Process {
    id: memoryProcess
    command: ["omarchy-models", "memory", "--json"]
    stdout: StdioCollector {
      onStreamFinished: root.modelMemory = root.parseModelMemory(text)
    }
  }

  function parseModelMemory(content) {
    try {
      var parsed = JSON.parse(content)
      var held = {}
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed))
        for (var id in parsed)
          if (typeof parsed[id] === "number" && parsed[id] >= 0) held[id] = parsed[id]
      return held
    } catch (e) {
      return {}
    }
  }

  property real memoryFreeGib: -1

  function readFreeMemory() {
    meminfoFile.reload()
  }

  function parseFreeMemory(content) {
    var fields = {}
    var rows = String(content || "").split("\n")
    for (var i = 0; i < rows.length; i++) {
      var match = rows[i].match(/^(\w+):\s+(\d+) kB/)
      if (match) fields[match[1]] = Number(match[2])
    }
    if (fields.MemAvailable === undefined) return -1
    return (fields.MemAvailable + (fields.GPUReclaim || 0)) / (1024 * 1024)
  }

  FileView {
    id: meminfoFile
    path: "/proc/meminfo"
    printErrors: false
    onLoaded: root.memoryFreeGib = root.parseFreeMemory(text())
  }

  Component.onCompleted: refreshLocal()
}
