pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import App

// Config view, one column: model core status, summary language, performance
// (what the model runs on and why, with the graphics and thread settings under
// Advanced) and appearance. Mirrors SummaryScreen's import set and Theme/bridge
// idioms. The "SAVED TO DISK" badge briefly fades in whenever the bridge emits
// savedFlash, confirming settings were persisted.
Item {
    id: screen
    objectName: "configScreen"

    // The ConsoleBridge, passed down from Main.qml.
    required property var bridge
    readonly property var modelInfo: screen.bridge.downloadInfo
    // The models listed; replaced only in refillRows, so the keyboard keeps its place.
    property var rows: []
    readonly property bool jobRunning: ["downloading", "importing", "verifying"].includes(screen.modelInfo.state)
    // The part of a job Cancel stops: bytes on their way, whichever model they are for.
    readonly property bool transferring: ["downloading", "importing"].includes(screen.modelInfo.state)
    // A job or a load writes into the folder it started in, so the folder stays until it ends.
    readonly property bool folderLocked: screen.jobRunning || ["loading", "preparing"].includes(screen.bridge.modelState)
    // The active model's file is one from elsewhere that the app cannot load; its row says why.
    readonly property bool modelUnusable: screen.modelInfo.state === "imported" && screen.rows.some(model => model.active && model.reason !== "")
    // The one control the model file's status allows: Verify, Repair, Resume or none.
    // A Verify or copy that found no verdict ("source") offers Verify again.
    // A Repair that failed left the damaged file, so Repair stays on offer.
    // A damaged model no download may fetch (a retired one) can only be verified,
    // and without an engine nothing resumes a download.
    readonly property string modelAction: {
        switch (screen.modelInfo.state) {
        case "verified":
            return "Verify";
        case "damaged":
            return screen.bridge.modelDownloadable ? "Repair" : "Verify";
        case "partial":
            return screen.bridge.engineMissing ? "" : "Resume";
        case "failed":
            if (screen.bridge.modelDownloadable && screen.rows.some(model => model.key === screen.modelInfo.modelId && model.status === "damaged"))
                return "Repair";
            return screen.modelInfo.errorKind === "source" && screen.modelInfo.sha256 !== "" ? "Verify" : "";
        default:
            return "";
        }
    }

    function gb(bytes: real): string {
        return (bytes / 1e9).toFixed(1);
    }

    // The model file's last result, or the running job. It names the file where that
    // is not the model named above it. VERIFIED means it matched the published
    // model when last hashed, never that every load checks it.
    function modelStatus(): string {
        const info = screen.modelInfo;
        const active = screen.rows.find(model => model.active)?.key ?? "";
        const named = info.modelId === active ? "" : " " + info.name;
        switch (info.state) {
        case "verified":
            return "● VERIFIED" + named + (info.hashedAt !== "" ? " · hashed " + info.hashedAt.slice(0, 10) : "");
        case "imported":
            return screen.modelUnusable ? "● CANNOT BE USED" : "● IMPORTED" + named + " · not tested by DocSummarizer";
        case "damaged":
            return "● DAMAGED" + named + " · " + (info.error !== "" ? info.error : "does not match the published model");
        case "partial":
            return "● PARTIAL" + named + " · " + screen.gb(info.bytesDone) + " of " + screen.gb(info.bytesTotal) + " GB";
        case "verifying":
            return "● VERIFYING" + named + "…";
        case "downloading":
            return "● DOWNLOADING " + info.name + " · " + screen.gb(info.bytesDone) + " of " + screen.gb(info.bytesTotal) + " GB";
        case "importing":
            return "● COPYING " + info.name + " · " + screen.gb(info.bytesDone) + " of " + screen.gb(info.bytesTotal) + " GB";
        case "failed":
            return info.error !== "" ? info.error : "● FAILED" + named;
        default:
            return "● NOT DOWNLOADED" + named;
        }
    }

    function modelStatusColor(): color {
        switch (screen.modelInfo.state) {
        case "verified":
            return Theme.accent;
        case "imported":
            return screen.modelUnusable ? Theme.statusError : Theme.accent;
        case "damaged":
        case "failed":
            return Theme.statusError;
        default:
            return Theme.brass;
        }
    }

    // The facts known now; an unknown one leaves no gap.
    function factsLine(facts: list<string>): string {
        return facts.filter(fact => fact !== "").join(" · ");
    }

    function contextFact(): string {
        return screen.bridge.contextSize > 0 ? "CTX " + screen.bridge.contextSize : "";
    }

    // The list row of model `key`, or null once it is gone.
    function rowOf(key: string): ModelRow {
        for (let index = 0; index < picker.count; ++index) {
            const row = picker.itemAt(index) as ModelRow;
            if (row !== null && row.rowKey === key)
                return row;
        }
        return null;
    }

    // The first of the controls that stay, whatever the list does, that takes the keyboard.
    function lastingControl(): Item {
        return [folderChoose, importAction, cancelAction, languageBox].find(item => item.visible && item.enabled);
    }

    // Give the keyboard to model `key`'s first action, else to a control that stays.
    function focusRow(key: string, reason: int) {
        const action = screen.rowOf(key)?.firstAction() ?? screen.lastingControl();
        action.forceActiveFocus(reason);
    }

    // The problem notice's ways into this screen, which may be open already: the
    // keyboard goes there, and its ring shows where, also after a mouse click.
    function show(control: Item) {
        scroller.awaitingLayout = true;
        control.forceActiveFocus(Qt.TabFocusReason);
    }
    // A model that can be selected, else one to download, else what else there is;
    // one that did not load last time comes after the others.
    function showModels() {
        const byHope = [...screen.rows.filter(model => model.lastError === ""), ...screen.rows.filter(model => model.lastError !== "")];
        const offers = byHope.map(model => screen.rowOf(model.key)?.firstAction() ?? null).filter(action => action !== null);
        const named = name => offers.find(action => action.objectName === name);
        screen.show(named("modelRowSelect") ?? named("modelRowDownload") ?? offers[0] ?? screen.lastingControl());
    }
    function showGraphics() {
        performanceAdvanced.expanded = true;
        screen.show(graphicsMode.nextItemInFocusChain(true));
    }

    // A transfer turns off the button that started it, and its end takes Cancel away:
    // the keyboard goes from the one to the other. Not after a click, where Space would
    // cancel a transfer nobody meant to cancel.
    function passKeyboard() {
        const next = screen.transferring ? cancelAction : importAction;
        if (!next.visible || !next.enabled)
            return;
        const gone = item => item.focus && !(item.visible && item.enabled);
        const inList = screen.rows.map(model => screen.rowOf(model.key)?.actions().find(gone) ?? null);
        const left = [importAction, fileAction, cancelAction, ...inList.filter(item => item !== null)].find(gone);
        if (!(left as ConsoleButton)?.keyed)
            return;
        scroller.awaitingLayout = true;
        next.forceActiveFocus(Qt.TabFocusReason);
        next.keyed = true;
    }
    // Later, once each button is on or off as the new state has it.
    onTransferringChanged: Qt.callLater(screen.passKeyboard)
    onJobRunningChanged: Qt.callLater(screen.passKeyboard)

    // Every change of the list rebuilds its rows; the one with the keyboard gets it back.
    function refillRows() {
        const held = screen.rows.map(model => screen.rowOf(model.key)).find(row => row !== null && row.focusedAction !== null);
        const key = held?.rowKey ?? "";
        const reason = (held?.focusedAction as ConsoleButton)?.focusReason ?? Qt.OtherFocusReason;
        screen.rows = screen.bridge.models;
        if (key !== "") {
            scroller.awaitingLayout = true;
            screen.focusRow(key, reason);
        }
    }

    function flashSaved() {
        savedBadge.opacity = 1;
        savedTimer.restart();
    }

    // Advanced opens fresh on every visit; it is never saved.
    onVisibleChanged: {
        if (screen.visible) {
            screen.bridge.refreshModels();
            Qt.callLater(screen.passKeyboard);
        } else {
            performanceAdvanced.expanded = false;
        }
    }
    Component.onCompleted: screen.refillRows()

    Connections {
        target: screen.bridge
        function onSavedFlash() {
            screen.flashSaved();
        }
        function onModelsChanged() {
            screen.refillRows();
        }
    }

    // Sent once a frame's layout is done and before it is drawn.
    Connections {
        target: screen.Window.window
        enabled: scroller.awaitingLayout
        function onAfterAnimating() {
            scroller.awaitingLayout = false;
            scroller.reveal(scroller.focusedItem);
        }
    }

    // A text a screen reader reads out as it stands.
    component Readout: Text {
        Accessible.role: Accessible.StaticText
        Accessible.name: text
    }

    Timer {
        id: savedTimer
        interval: 1700
        repeat: false
        onTriggered: savedBadge.opacity = 0
    }

    Flickable {
        id: scroller
        // A control the keyboard reaches is scrolled into the window.
        readonly property Item focusedItem: screen.Window.activeFocusItem
        // Rows just rebuilt all read one height until the next frame lays them
        // out, so scrolling to one of them waits for that frame.
        property bool awaitingLayout: false
        // The control last scrolled to. It may lose the keyboard and get it back with
        // the window or the screen; the view stays where the user left it.
        property Item revealed: null

        function reveal(item: Item) {
            let above = item;
            while (above !== null && above !== column)
                above = above.parent;
            if (above === null)
                return;
            const margin = 12;
            const top = item.mapToItem(scroller.contentItem, 0, 0).y - margin;
            const bottom = top + item.height + 2 * margin;
            if (top < scroller.contentY)
                scroller.contentY = Math.max(0, top);
            else if (bottom > scroller.contentY + scroller.height)
                scroller.contentY = Math.min(scroller.contentHeight, bottom) - scroller.height;
        }

        onFocusedItemChanged: {
            if (!scroller.focusedItem?.activeFocusOnTab || scroller.focusedItem === scroller.revealed)
                return;
            scroller.revealed = scroller.focusedItem;
            if (!scroller.awaitingLayout)
                scroller.reveal(scroller.focusedItem);
        }
        anchors.fill: parent
        contentWidth: width
        contentHeight: column.implicitHeight + 48
        clip: true

        ColumnLayout {
            id: column
            x: 24
            y: 24
            width: parent.width - 48
            spacing: 18

            // -- Header ---------------------------------------------------- //
            RowLayout {
                Layout.fillWidth: true
                spacing: 16
                ColumnLayout {
                    spacing: 4
                    Readout {
                        text: "CONFIGURATION"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.4
                    }
                    Readout {
                        text: "System & Compute"
                        color: Theme.ink
                        font.family: Theme.serif
                        font.pixelSize: 28
                    }
                }
                Item {
                    Layout.fillWidth: true
                }
                Row {
                    id: savedBadge
                    spacing: 8
                    opacity: 0
                    Behavior on opacity {
                        NumberAnimation {
                            duration: 280
                        }
                    }
                    Rectangle {
                        width: 8
                        height: 8
                        radius: 4
                        anchors.verticalCenter: parent.verticalCenter
                        color: Theme.accent
                    }
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: "SAVED TO DISK"
                        color: Theme.accent
                        font.family: Theme.mono
                        font.pixelSize: 10
                        font.letterSpacing: 1.4
                    }
                }
            }

            // -- Cards ----------------------------------------------------- //
            // (1) MODEL CORE ------------------------------------------------- //
            Rectangle {
                objectName: "configModel"
                Layout.fillWidth: true
                Layout.preferredHeight: modelCol.implicitHeight + 36
                radius: 4
                color: Theme.block
                border.width: 1
                border.color: Theme.line
                ColumnLayout {
                    id: modelCol
                    x: 18
                    y: 18
                    width: parent.width - 36
                    spacing: 8
                    Readout {
                        text: "MODEL CORE"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.2
                    }
                    Readout {
                        Layout.fillWidth: true
                        text: screen.bridge.modelName !== "" ? screen.bridge.modelName : "No model selected"
                        textFormat: Text.PlainText
                        color: Theme.ink
                        font.family: Theme.serif
                        font.pixelSize: 22
                        wrapMode: Text.WordWrap
                    }
                    Readout {
                        Layout.fillWidth: true
                        visible: text !== ""
                        text: screen.factsLine([screen.bridge.modelQuant, screen.bridge.modelSizeGb.toFixed(1) !== "0.0" ? screen.bridge.modelSizeGb.toFixed(1) + " GB" : "", screen.contextFact()])
                        textFormat: Text.PlainText
                        color: Theme.text
                        font.family: Theme.mono
                        font.pixelSize: 11
                        font.letterSpacing: 0.6
                        wrapMode: Text.WordWrap
                    }
                    Readout {
                        objectName: "configModelStatus"
                        Layout.fillWidth: true
                        text: screen.modelStatus()
                        textFormat: Text.PlainText
                        color: screen.modelStatusColor()
                        font.family: Theme.mono
                        font.pixelSize: 10
                        font.letterSpacing: 1
                        wrapMode: Text.WordWrap
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10
                        ConsoleButton {
                            id: fileAction
                            objectName: "configModelAction"
                            visible: screen.modelAction !== ""
                            // Repair and Resume download; Verify only reads the file.
                            enabled: screen.modelAction === "Verify" ? screen.modelInfo.state !== "verifying" : screen.modelInfo.allowed
                            text: screen.modelAction
                            onClicked: screen.modelAction === "Verify" ? screen.bridge.verifyModel() : screen.bridge.beginDownload(screen.modelInfo.modelId)
                        }
                        ConsoleButton {
                            id: cancelAction
                            objectName: "configCancel"
                            visible: screen.transferring
                            text: "Cancel"
                            Accessible.name: (screen.modelInfo.state === "importing" ? "Cancel the copy of " : "Cancel the download of ") + screen.modelInfo.name
                            onClicked: screen.bridge.cancelDownload()
                        }
                        ConsoleButton {
                            id: importAction
                            objectName: "configImport"
                            enabled: !screen.jobRunning
                            text: "Use a model file I already have…"
                            onClicked: importDialog.open()
                        }
                        Item {
                            Layout.fillWidth: true
                        }
                    }
                    Readout {
                        objectName: "configModelNote"
                        Layout.fillWidth: true
                        visible: text !== ""
                        // What a download click fetches, said before any byte moves, or
                        // why a file cannot be chosen now.
                        text: {
                            const info = screen.modelInfo;
                            if (screen.jobRunning)
                                return "Another model file can be used once the running download, copy or check has finished.";
                            if (screen.modelAction === "Repair")
                                return "Downloads " + screen.gb(info.bytesTotal) + " GB from " + info.host;
                            if (screen.modelAction === "Resume")
                                return screen.gb(info.bytesDone) + " of " + screen.gb(info.bytesTotal) + " GB downloaded";
                            return "";
                        }
                        color: Theme.faint
                        font.family: Theme.mono
                        font.pixelSize: 10
                        font.letterSpacing: 0.6
                        wrapMode: Text.WordWrap
                    }
                    FileDialog {
                        id: importDialog
                        title: "Choose a model file"
                        nameFilters: ["GGUF model (*.gguf)"]
                        onAccepted: screen.bridge.importModelFile(selectedFile.toString())
                    }

                    Readout {
                        Layout.topMargin: 10
                        visible: screen.rows.length > 0
                        text: "MODELS"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.2
                    }
                    Repeater {
                        id: picker
                        objectName: "modelPicker"
                        model: screen.rows
                        delegate: ModelRow {
                            id: modelRow
                            Layout.fillWidth: true
                            Layout.topMargin: 6
                            bridge: screen.bridge
                            jobRunning: screen.jobRunning
                            onRemoveAsked: removeDialog.ask(modelRow.modelData)
                        }
                    }

                    Readout {
                        Layout.topMargin: 10
                        text: "MODELS FOLDER"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.2
                    }
                    Readout {
                        objectName: "modelsFolderPath"
                        Layout.fillWidth: true
                        text: screen.bridge.modelsDir
                        textFormat: Text.PlainText
                        color: Theme.text
                        font.family: Theme.mono
                        font.pixelSize: 11
                        font.letterSpacing: 0.6
                        wrapMode: Text.WrapAnywhere
                    }
                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10
                        ConsoleButton {
                            id: folderChoose
                            objectName: "modelsFolderChoose"
                            enabled: !screen.folderLocked
                            text: "Choose folder…"
                            Accessible.name: "Choose the models folder"
                            onClicked: folderDialog.open()
                        }
                        ConsoleButton {
                            objectName: "modelsFolderDefault"
                            visible: !screen.bridge.modelsDirIsDefault
                            enabled: !screen.folderLocked
                            text: "Use default folder"
                            Accessible.name: "Use the default models folder"
                            onClicked: screen.bridge.setModelsDir("")
                        }
                        Item {
                            Layout.fillWidth: true
                        }
                    }
                    Readout {
                        objectName: "modelsFolderNote"
                        Layout.fillWidth: true
                        text: screen.folderLocked ? "The folder can be changed once the model has finished loading, downloading, copying or being checked." : "Changing the folder moves and deletes nothing."
                        color: Theme.faint
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                    }
                    FolderDialog {
                        id: folderDialog
                        title: "Choose the models folder"
                        onAccepted: screen.bridge.setModelsDir(selectedFolder.toString())
                    }
                }
            }

            // (2) SUMMARY LANGUAGE ------------------------------------------- //
            Rectangle {
                objectName: "configLanguage"
                Layout.fillWidth: true
                Layout.preferredHeight: languageCol.implicitHeight + 36
                radius: 4
                color: Theme.block
                border.width: 1
                border.color: Theme.line
                ColumnLayout {
                    id: languageCol
                    x: 18
                    y: 18
                    width: parent.width - 36
                    spacing: 10
                    Readout {
                        text: "SUMMARY LANGUAGE"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.2
                    }
                    ComboBox {
                        id: languageBox
                        objectName: "languageBox"
                        Layout.preferredWidth: 280
                        Layout.preferredHeight: 38
                        Accessible.name: "Summary language"
                        font.family: Theme.ui
                        font.pixelSize: 12
                        // The style draws the box, its list and the entry under the
                        // keyboard or the mouse in these.
                        palette {
                            buttonText: Theme.ink
                            text: Theme.ink
                            window: Theme.block
                            dark: Theme.label
                            mid: Theme.dim
                            light: Theme.accent
                            midlight: Theme.accentDeep
                            highlightedText: Theme.inkOnAccent
                        }
                        background: Rectangle {
                            radius: 2
                            color: "transparent"
                            border.width: 1
                            border.color: Theme.line2

                            FocusRing {
                                control: languageBox
                            }
                        }
                        // Stored values stay plain names; only labels are dressed up.
                        readonly property var labels: screen.bridge.outputLanguages.map(name => languageBox.labelFor(name))
                        model: labels
                        currentIndex: screen.bridge.outputLanguages.indexOf(screen.bridge.outputLanguage)
                        // A language hand-edited into settings.json need not be
                        // on the list; show it rather than a blank box.
                        displayText: currentIndex >= 0 ? labels[currentIndex] : screen.bridge.outputLanguage
                        onActivated: index => screen.bridge.setOutputLanguage(screen.bridge.outputLanguages[index])

                        function labelFor(name) {
                            if (name === "auto")
                                return "Auto — match the document";
                            return name === "Chinese" ? "Chinese (Simplified)" : name;
                        }
                    }
                    Readout {
                        objectName: "languageHint"
                        Layout.fillWidth: true
                        text: screen.bridge.outputLanguage === "auto" ? "Summaries follow the document's own language. Applies to the next summary." : "Summaries are written in " + languageBox.labelFor(screen.bridge.outputLanguage) + " whatever the document's language. Applies to the next summary."
                        color: Theme.faint
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                    }
                }
            }

            // (3) PERFORMANCE ------------------------------------------------ //
            Rectangle {
                id: performance
                objectName: "configPerformance"
                Layout.fillWidth: true
                Layout.preferredHeight: performanceCol.implicitHeight + 36
                radius: 4
                color: Theme.block
                border.width: 1
                border.color: Theme.line

                // What the model runs on, from the bridge: loaded, else what the next load would use.
                readonly property var compute: screen.bridge.compute
                // Set once the graphics card has been preparing for 3 s.
                property bool preparingLong: false
                readonly property string guardHint: "The app stopped unexpectedly while using the graphics card, so it is using the processor."

                // Why the processor or the graphics card is used; "" when nothing is known yet.
                function reasonHint(reason: string, libReason: string): string {
                    switch (reason) {
                    case "":
                        return "";
                    case "gpu_full":
                        return "Chosen automatically: the model runs on the graphics card.";
                    case "gpu_partial":
                        return "Part of the model fits on the graphics card; the rest runs on the processor.";
                    case "no_discrete_gpu":
                        return "No supported graphics card was found, so the processor is used.";
                    case "gpu_too_small":
                        return "The graphics card has too little free memory for this model.";
                    case "gpu_runtime_unavailable":
                        return performance.runtimeHint(libReason);
                    case "model_unrated":
                        return "This model's memory need on the graphics card is unknown, so the processor is used.";
                    case "user_off":
                        return "Turned off in Advanced: slower, and leaves the graphics card free.";
                    case "guard_suspended":
                        return performance.guardHint;
                    case "fallback_load":
                    case "fallback_inference":
                        return "The graphics card could not run the model, so the processor is used until the app restarts or the graphics setting changes.";
                    }
                    return "";
                }

                // Why the graphics runtime is not in use, by the library set's reason.
                function runtimeHint(libReason: string): string {
                    switch (libReason) {
                    case "cpu-lacks-avx2":
                    case "cpu-features-unknown":
                        return "Running in a slower compatibility mode, without the graphics card.";
                    case "vulkan-load-failed":
                        return "The graphics runtime could not start, so the processor is used.";
                    case "vulkan-probe-crashed":
                    case "gpu-guard":
                        return performance.guardHint;
                    }
                    return "The processor is used.";
                }

                function runningOn(c: var): string {
                    if (c.loaded && c.onGpu)
                        return "Running on " + c.device + " · " + c.layersOnGpu + " of " + c.layersTotal + " layers";
                    if (c.loaded)
                        return "Running on the processor · " + c.threads + " threads";
                    if (c.device !== "")
                        return "The next model load uses " + c.device;
                    return "The next model load uses the processor · " + c.threads + " threads";
                }

                Timer {
                    interval: 3000
                    running: screen.bridge.modelState === "preparing"
                    onTriggered: performance.preparingLong = true
                    onRunningChanged: {
                        if (screen.bridge.modelState !== "preparing")
                            performance.preparingLong = false;
                    }
                }

                ColumnLayout {
                    id: performanceCol
                    x: 18
                    y: 18
                    width: parent.width - 36
                    spacing: 10
                    Readout {
                        text: "PERFORMANCE"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.2
                    }
                    Readout {
                        Layout.fillWidth: true
                        text: performance.runningOn(performance.compute)
                        color: Theme.ink
                        font.family: Theme.body
                        font.pixelSize: 14
                        wrapMode: Text.WordWrap
                    }
                    Readout {
                        Layout.fillWidth: true
                        visible: text !== ""
                        text: performance.reasonHint(performance.compute.reason, performance.compute.libReason)
                        color: Theme.faint
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                    }
                    Readout {
                        objectName: "ramShortfallLine"
                        readonly property var low: performance.compute.ramShortfall
                        Layout.fillWidth: true
                        visible: low.needGb !== undefined
                        text: visible ? "The model needs about " + low.needGb.toFixed(1) + " GB of memory, and " + low.availableGb.toFixed(1) + " GB was free when it was loaded. Closing other programs helps." : ""
                        textFormat: Text.PlainText
                        color: Theme.brass
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                    }
                    ConsoleButton {
                        id: gpuRearm
                        objectName: "gpuRearm"
                        visible: performance.compute.suspended === true
                        text: "Use graphics card again"
                        Accessible.name: "Use graphics card again"
                        onClicked: screen.bridge.resumeGpu()
                    }
                    Readout {
                        Layout.fillWidth: true
                        visible: performance.compute.restartNeeded === true
                        text: "The graphics card will be used again from the next start."
                        color: Theme.text
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                    }
                    Readout {
                        objectName: "gpuPending"
                        Layout.fillWidth: true
                        visible: performance.compute.pendingSwitch === true
                        text: "Will switch when this finishes"
                        color: Theme.brass
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                    }
                    Readout {
                        Layout.fillWidth: true
                        visible: performance.preparingLong
                        text: "Preparing the graphics card — the first time can take up to about a minute."
                        color: Theme.text
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                    }
                    ConsoleButton {
                        id: performanceAdvanced
                        objectName: "performanceAdvanced"
                        property bool expanded: false
                        text: performanceAdvanced.expanded ? "Advanced ▾" : "Advanced ▸"
                        Accessible.name: "Advanced performance settings"
                        onClicked: performanceAdvanced.expanded = !performanceAdvanced.expanded
                    }
                    ColumnLayout {
                        Layout.fillWidth: true
                        visible: performanceAdvanced.expanded
                        spacing: 10
                        Readout {
                            text: "GRAPHICS CARD"
                            color: Theme.inkSoft
                            font.family: Theme.ui
                            font.pixelSize: 12
                            font.letterSpacing: 0.6
                        }
                        SegmentedControl {
                            id: graphicsMode
                            objectName: "graphicsMode"
                            Accessible.name: "Graphics card"
                            options: ["automatic", "off"]
                            current: screen.bridge.gpuMode === "off" ? "off" : "automatic"
                            onSelected: value => screen.bridge.setGpuMode(value === "automatic" ? "auto" : "off")
                        }
                        Readout {
                            Layout.fillWidth: true
                            text: "Automatic uses a supported graphics card when the model fits. Changing it reloads the model after any running job finishes."
                            color: Theme.faint
                            font.family: Theme.body
                            font.pixelSize: 12
                            wrapMode: Text.WordWrap
                        }
                        Readout {
                            text: "PROCESSOR THREADS"
                            color: Theme.inkSoft
                            font.family: Theme.ui
                            font.pixelSize: 12
                            font.letterSpacing: 0.6
                        }
                        SegmentedControl {
                            objectName: "threadsMode"
                            Accessible.name: "Thread count mode"
                            options: ["automatic", "custom"]
                            current: screen.bridge.threadsAuto ? "automatic" : "custom"
                            onSelected: value => screen.bridge.setThreads(value === "automatic" ? 0 : Math.round(threadSlider.value))
                        }
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 12
                            Slider {
                                id: threadSlider
                                objectName: "threadSlider"
                                Layout.fillWidth: true
                                Accessible.name: "Processor threads"
                                from: 1
                                to: screen.bridge.cpuCount
                                stepSize: 1
                                enabled: !screen.bridge.threadsAuto
                                value: screen.bridge.threadsAuto ? screen.bridge.autoThreads : screen.bridge.threads
                                // Saved on release and on each key step, never per drag tick.
                                onPressedChanged: {
                                    if (!threadSlider.pressed)
                                        screen.bridge.setThreads(Math.round(threadSlider.value));
                                }
                                onMoved: {
                                    if (!threadSlider.pressed)
                                        screen.bridge.setThreads(Math.round(threadSlider.value));
                                }

                                FocusRing {
                                    control: threadSlider
                                }
                            }
                            Readout {
                                text: Math.round(threadSlider.value) + " of " + screen.bridge.cpuCount
                                color: Theme.accent
                                font.family: Theme.mono
                                font.pixelSize: 11
                                font.letterSpacing: 0.6
                            }
                        }
                        Readout {
                            Layout.fillWidth: true
                            text: "Automatic uses the performance cores. More is not always faster. Applies to the next summary."
                            color: Theme.faint
                            font.family: Theme.body
                            font.pixelSize: 12
                            wrapMode: Text.WordWrap
                        }
                        Readout {
                            Layout.fillWidth: true
                            text: screen.factsLine([screen.bridge.modelQuant, screen.contextFact(), "GPU LAYERS " + performance.compute.layersOnGpu + "/" + performance.compute.layersTotal, performance.compute.threads + " THREADS"])
                            textFormat: Text.PlainText
                            color: Theme.text
                            font.family: Theme.mono
                            font.pixelSize: 11
                            font.letterSpacing: 0.6
                            wrapMode: Text.WordWrap
                        }
                    }
                }
            }

            // (4) APPEARANCE ------------------------------------------------- //
            Rectangle {
                objectName: "configAppearance"
                Layout.fillWidth: true
                Layout.preferredHeight: appearanceCol.implicitHeight + 36
                radius: 4
                color: Theme.block
                border.width: 1
                border.color: Theme.line
                ColumnLayout {
                    id: appearanceCol
                    x: 18
                    y: 18
                    width: parent.width - 36
                    spacing: 10
                    Readout {
                        text: "APPEARANCE"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.2
                    }
                    SegmentedControl {
                        Accessible.name: "Appearance"
                        options: ["System", "Light", "Dark"]
                        current: screen.bridge.appearance
                        onSelected: value => {
                            screen.bridge.setAppearance(value);
                            Theme.applyMode(value);
                        }
                    }
                }
            }
        }
    }

    // One dialog for every row: a change of the list rebuilds the rows, never this.
    Dialog {
        id: removeDialog
        objectName: "removeModelDialog"
        property string key: ""
        property string name: ""
        property string path: ""
        property string size: ""
        property bool link: false
        property int reason: Qt.OtherFocusReason
        readonly property string consequence: removeDialog.link ? "Only the link at " + removeDialog.path + " is removed. The model file it points to stays." : removeDialog.size + " at " + removeDialog.path + " is deleted from this computer."

        function ask(model: var) {
            const row = screen.rowOf(model.key);
            removeDialog.key = model.key;
            removeDialog.name = model.name;
            removeDialog.path = model.path;
            removeDialog.link = model.link;
            removeDialog.size = row.size(model.sizeBytes);
            removeDialog.reason = (row.focusedAction as ConsoleButton)?.focusReason ?? Qt.OtherFocusReason;
            removeDialog.open();
        }

        parent: Overlay.overlay
        anchors.centerIn: parent
        width: Math.min(560, screen.width - 48)
        modal: true
        focus: true
        padding: 20
        title: "Delete this model file?"
        onOpened: removeCancel.forceActiveFocus(removeDialog.reason)
        onClosed: screen.focusRow(removeDialog.key, removeDialog.reason)

        Overlay.modal: Rectangle {
            color: Theme.overlay
        }
        background: Rectangle {
            radius: 4
            color: Theme.block
            border.width: 1
            border.color: Theme.line2
        }
        header: null

        ColumnLayout {
            anchors.fill: parent
            spacing: 12
            Readout {
                Layout.fillWidth: true
                text: "Delete " + removeDialog.name + "?"
                textFormat: Text.PlainText
                color: Theme.ink
                font.family: Theme.serif
                font.pixelSize: 22
                wrapMode: Text.WrapAtWordBoundaryOrAnywhere
            }
            Readout {
                Layout.fillWidth: true
                text: removeDialog.consequence
                textFormat: Text.PlainText
                color: Theme.text
                font.family: Theme.body
                font.pixelSize: 13
                wrapMode: Text.WrapAtWordBoundaryOrAnywhere
            }
            RowLayout {
                Layout.fillWidth: true
                spacing: 10
                Item {
                    Layout.fillWidth: true
                }
                ConsoleButton {
                    id: removeCancel
                    objectName: "removeModelCancel"
                    text: "Cancel"
                    onClicked: removeDialog.close()
                }
                ConsoleButton {
                    objectName: "removeModelConfirm"
                    text: "Delete"
                    Accessible.name: "Delete " + removeDialog.name
                    Accessible.description: removeDialog.consequence
                    onClicked: {
                        screen.bridge.removeModel(removeDialog.key);
                        removeDialog.close();
                    }
                }
            }
        }
    }
}
