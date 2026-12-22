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
    // The one control the model file's status allows: Verify, Repair, Resume or none.
    // A Verify or copy that found no verdict ("source") offers Verify again.
    // A damaged model no download may fetch (a retired one) can only be verified.
    readonly property string modelAction: {
        switch (screen.modelInfo.state) {
        case "verified":
            return "Verify";
        case "damaged":
            return screen.bridge.modelDownloadable ? "Repair" : "Verify";
        case "partial":
            return "Resume";
        case "failed":
            return screen.modelInfo.errorKind === "source" && screen.modelInfo.sha256 !== "" ? "Verify" : "";
        default:
            return "";
        }
    }

    function gb(bytes: real): string {
        return (bytes / 1e9).toFixed(1);
    }

    // The model file's last result. VERIFIED means it matched the published
    // model when last hashed, never that every load checks it.
    function modelStatus(): string {
        const info = screen.modelInfo;
        switch (info.state) {
        case "verified":
            return "● VERIFIED" + (info.hashedAt !== "" ? " · hashed " + info.hashedAt.slice(0, 10) : "");
        case "imported":
            return "● IMPORTED · not tested by DocSummarizer";
        case "damaged":
            return "● DAMAGED · does not match the published model";
        case "partial":
            return "● PARTIAL · " + screen.gb(info.bytesDone) + " of " + screen.gb(info.bytesTotal) + " GB";
        case "verifying":
            return "● VERIFYING…";
        case "downloading":
            return "● DOWNLOADING · " + screen.gb(info.bytesDone) + " of " + screen.gb(info.bytesTotal) + " GB";
        case "importing":
            return "● COPYING A MODEL FILE…";
        case "failed":
            return info.error !== "" ? info.error : "● FAILED";
        default:
            return "● NOT DOWNLOADED";
        }
    }

    function modelStatusColor(): color {
        switch (screen.modelInfo.state) {
        case "verified":
        case "imported":
            return Theme.accent;
        case "damaged":
        case "failed":
            return Theme.statusError;
        default:
            return Theme.brass;
        }
    }

    function flashSaved() {
        savedBadge.opacity = 1;
        savedTimer.restart();
    }

    // Advanced opens fresh on every visit; it is never saved.
    onVisibleChanged: {
        if (!screen.visible)
            performanceAdvanced.expanded = false;
    }

    Connections {
        target: screen.bridge
        function onSavedFlash() {
            screen.flashSaved();
        }
    }

    Timer {
        id: savedTimer
        interval: 1700
        repeat: false
        onTriggered: savedBadge.opacity = 0
    }

    Flickable {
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
                    Text {
                        text: "CONFIGURATION"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.4
                    }
                    Text {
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
                    Text {
                        text: "MODEL CORE"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.2
                    }
                    Text {
                        Layout.fillWidth: true
                        text: screen.bridge.modelName !== "" ? screen.bridge.modelName : "No model selected"
                        textFormat: Text.PlainText
                        color: Theme.ink
                        font.family: Theme.serif
                        font.pixelSize: 22
                        wrapMode: Text.WordWrap
                    }
                    Text {
                        Layout.fillWidth: true
                        text: screen.bridge.modelQuant + " · " + screen.bridge.modelSizeGb.toFixed(1) + " GB · CTX " + screen.bridge.contextSize
                        textFormat: Text.PlainText
                        color: Theme.text
                        font.family: Theme.mono
                        font.pixelSize: 11
                        font.letterSpacing: 0.6
                        wrapMode: Text.WordWrap
                    }
                    Text {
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
                            objectName: "configModelAction"
                            visible: screen.modelAction !== ""
                            // Repair and Resume download; Verify only reads the file.
                            enabled: screen.modelAction === "Verify" ? screen.modelInfo.state !== "verifying" : screen.modelInfo.allowed
                            text: screen.modelAction
                            onClicked: screen.modelAction === "Verify" ? screen.bridge.verifyModel() : screen.bridge.beginDownload(screen.modelInfo.modelId)
                        }
                        ConsoleButton {
                            objectName: "configImport"
                            text: "Use a model file I already have…"
                            onClicked: importDialog.open()
                        }
                        Item {
                            Layout.fillWidth: true
                        }
                    }
                    Text {
                        objectName: "configModelNote"
                        Layout.fillWidth: true
                        visible: text !== ""
                        // What a download click fetches, said before any byte moves.
                        text: {
                            const info = screen.modelInfo;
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
                    Text {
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
                        Accessible.name: "Summary language"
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
                    Text {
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
                    Text {
                        text: "PERFORMANCE"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.2
                    }
                    Text {
                        Layout.fillWidth: true
                        text: performance.runningOn(performance.compute)
                        color: Theme.ink
                        font.family: Theme.body
                        font.pixelSize: 14
                        wrapMode: Text.WordWrap
                    }
                    Text {
                        Layout.fillWidth: true
                        visible: text !== ""
                        text: performance.reasonHint(performance.compute.reason, performance.compute.libReason)
                        color: Theme.faint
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
                    Text {
                        Layout.fillWidth: true
                        visible: performance.compute.restartNeeded === true
                        text: "The graphics card will be used again from the next start."
                        color: Theme.text
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                    }
                    Text {
                        objectName: "gpuPending"
                        Layout.fillWidth: true
                        visible: performance.compute.pendingSwitch === true
                        text: "Will switch when this finishes"
                        color: Theme.brass
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.WordWrap
                    }
                    Text {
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
                        Text {
                            text: "GRAPHICS CARD"
                            color: Theme.inkSoft
                            font.family: Theme.ui
                            font.pixelSize: 12
                            font.letterSpacing: 0.6
                        }
                        SegmentedControl {
                            objectName: "graphicsMode"
                            Accessible.name: "Graphics card"
                            options: ["automatic", "off"]
                            current: screen.bridge.gpuMode === "off" ? "off" : "automatic"
                            onSelected: value => screen.bridge.setGpuMode(value === "automatic" ? "auto" : "off")
                        }
                        Text {
                            Layout.fillWidth: true
                            text: "Automatic uses a supported graphics card when the model fits. Changing it reloads the model after any running job finishes."
                            color: Theme.faint
                            font.family: Theme.body
                            font.pixelSize: 12
                            wrapMode: Text.WordWrap
                        }
                        Text {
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
                                    visible: threadSlider.visualFocus
                                }
                            }
                            Text {
                                text: Math.round(threadSlider.value) + " of " + screen.bridge.cpuCount
                                color: Theme.accent
                                font.family: Theme.mono
                                font.pixelSize: 11
                                font.letterSpacing: 0.6
                            }
                        }
                        Text {
                            Layout.fillWidth: true
                            text: "Automatic uses the performance cores. More is not always faster. Applies to the next summary."
                            color: Theme.faint
                            font.family: Theme.body
                            font.pixelSize: 12
                            wrapMode: Text.WordWrap
                        }
                        Text {
                            Layout.fillWidth: true
                            text: screen.bridge.modelQuant + " · CTX " + screen.bridge.contextSize + " · GPU LAYERS " + performance.compute.layersOnGpu + "/" + performance.compute.layersTotal + " · " + performance.compute.threads + " THREADS"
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
                    Text {
                        text: "APPEARANCE"
                        color: Theme.label
                        font.family: Theme.ui
                        font.pixelSize: 10
                        font.letterSpacing: 2.2
                    }
                    SegmentedControl {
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
}
