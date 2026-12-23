pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import QtQuick.Dialogs
import App

// Batch queue: pick a folder, see what a run would do to each file, run it, and
// watch per-file status (QUEUED → PROCESSING → DONE / FAILED / STOPPED, or SKIPPED)
// plus an overall bar. The rows are always what Process All would do now: every
// change of folder or option reads the folder anew. The end of a run does not, so
// its rows stay to be read; a return to the screen or to the window looks for what
// changed in the folder, and what became of the other files stays.
Item {
    id: screen
    objectName: "batchScreen"

    // The ConsoleBridge, passed down from Main.qml.
    required property var bridge

    property string folder: ""
    property string outDir: ""
    // The batch's own type: the open document on Summary keeps the one it has.
    property string batchType: ""
    property string batchFormat: "txt"
    property alias recursive: recursiveToggle.checked
    property alias overwrite: overwriteToggle.checked
    property int doneCount: 0
    property int totalCount: 0
    property real progress: 0
    // How the last run ended, until the next one starts or a folder is chosen.
    property var lastResult: ({})
    // The folder is being read; the rows on show are from before.
    readonly property bool scanning: screen.bridge.batchState === "scanning"
    // It is the folder on show that is read again, so its rows still count.
    property bool lookingAgain: false
    // The last press of the button for both started a run, not a Stop.
    property bool startedByClick: false

    // That button has the keyboard because it was clicked: no focus ring moves on with it.
    property bool focusedByClick: false

    // No batch runs, so the folder and the options can change.
    readonly property bool idle: ["idle", "scanning"].includes(screen.bridge.batchState)
    // A single document's summary has the model, or waits for it.
    readonly property bool summaryAsked: ["queued", "running", "stopping"].includes(screen.bridge.summaryState)
    // Read once per change: each look at the bridge's list copies all of it.
    property var rows: []
    // How many rows have each status, how many of the waiting ones replace a summary,
    // and how many of the skipped ones can have none.
    readonly property var tally: {
        const found = {
            QUEUED: 0,
            PROCESSING: 0,
            SKIPPED: 0,
            DONE: 0,
            FAILED: 0,
            STOPPED: 0,
            replacing: 0,
            refused: 0
        };
        for (const row of screen.rows) {
            found[row.status] += 1;
            // A waiting file has a reason only when its summary is there already.
            if (row.status === "QUEUED" && row.reason !== "")
                found.replacing += 1;
            if (row.status === "SKIPPED" && row.refused)
                found.refused += 1;
        }
        return found;
    }
    // What a run would take on: what waits, and what the last one did not finish.
    readonly property int openCount: screen.tally.QUEUED + screen.tally.STOPPED + screen.tally.FAILED
    readonly property string summaryRuns: "A summary is running. Wait for it to end, or stop it."
    // Why Process All is off, "" when it is not.
    readonly property string reason: screen.whyNot()

    Component.onCompleted: {
        screen.rows = screen.bridge.batchRows;
        screen.batchType = screen.bridge.summaryType;
    }
    onVisibleChanged: screen.lookAgain()
    Window.onActiveChanged: {
        if (screen.Window.active)
            screen.lookAgain();
    }
    onBatchTypeChanged: screen.rescan()
    onBatchFormatChanged: screen.rescan()
    onRecursiveChanged: screen.rescan()
    onOverwriteChanged: screen.rescan()

    function chooseFolder(path: string): void {
        if (!screen.idle)
            return;
        // The same folder again starts over, into the output folder it has.
        if (path !== screen.folder)
            screen.outDir = screen.bridge.defaultBatchOutput(path);
        screen.folder = path;
        screen.lastResult = {};
        list.positionViewAtBeginning();
        screen.rescan();
    }
    function chooseOutput(path: string): void {
        if (!screen.idle)
            return;
        screen.outDir = path;
        screen.lastResult = {};
        screen.rescan();
    }
    function batchOptions(): var {
        return {
            summaryType: screen.batchType,
            format: screen.batchFormat,
            recursive: screen.recursive,
            overwrite: screen.overwrite
        };
    }
    function resetCounts(): void {
        screen.doneCount = 0;
        screen.totalCount = 0;
        screen.progress = 0;
    }
    function rescan(): void {
        if (screen.folder === "" || !screen.idle)
            return;
        screen.resetCounts();
        screen.lookingAgain = false;
        screen.bridge.batchScan(screen.folder, screen.outDir, screen.batchOptions());
    }
    // Files may have come or gone while the user was elsewhere.
    function lookAgain(): void {
        if (!screen.visible || screen.folder === "" || !screen.idle || screen.scanning)
            return;
        screen.lookingAgain = true;
        screen.bridge.batchScan(screen.folder, screen.outDir, Object.assign(screen.batchOptions(), {
            again: true
        }));
    }
    // Show the bridge's rows. Another number of them builds the list anew, which
    // throws it back to its top: the file at the top of the view goes there again.
    function showRows(): void {
        const next = screen.bridge.batchRows;
        const y = list.contentY;
        const stays = next.length === screen.rows.length || list.atYBeginning;
        // A point between two rows is in neither.
        const at = stays ? -1 : Math.max(list.indexAt(0, y), list.indexAt(0, y + list.spacing));
        const name = at < 0 ? "" : screen.rows[at].name;
        const offset = at < 0 ? 0 : y - list.itemAtIndex(at).y;
        screen.rows = next;
        const now = at < 0 ? -1 : next.findIndex(row => row.name === name);
        if (now < 0)
            return;
        list.positionViewAtIndex(now, ListView.Beginning);
        list.scrollBy(offset);
    }
    function start(): void {
        screen.resetCounts();
        screen.lastResult = {};
        screen.bridge.batchProcess(screen.folder, screen.outDir, screen.batchOptions());
    }

    // What a press of the one button for both does.
    function startOrStop(): void {
        screen.startedByClick = screen.idle;
        screen.focusedByClick = processButton.focusReason === Qt.MouseFocusReason;
        if (screen.idle)
            screen.start();
        else
            screen.bridge.cancelBatch();
    }

    // A finished batch turns off the button that has the keyboard: on to what comes next.
    function passFocusOn(): void {
        if (processButton.focus && !processButton.enabled && openOutputButton.visible)
            openOutputButton.forceActiveFocus(screen.focusedByClick ? Qt.MouseFocusReason : Qt.TabFocusReason);
    }

    // The first thing that keeps Process All from running, in words.
    function whyNot(): string {
        if (screen.folder === "")
            return "Choose a folder of documents first.";
        if (screen.scanning && !screen.lookingAgain)
            return "Reading the folder…";
        if (screen.bridge.batchRefusal !== "")
            return screen.bridge.batchRefusal;
        if (screen.rows.length === 0)
            return "The folder could not be read. Choose it again.";
        // What to do next depends on what is in the folder now.
        if (screen.openCount === 0 && screen.scanning)
            return "Reading the folder…";
        if (screen.openCount === 0 && screen.tally.refused > 0)
            return "Nothing is left to run, but not every file has a summary: a row says why.";
        if (screen.openCount === 0)
            return screen.overwrite ? "Every file is done. Choose the folder again to start over." : "Every summary already exists. Turn on Replace existing to write them again.";
        switch (screen.bridge.modelState) {
        case "ready":
            break;
        case "missing":
            return "There is no model yet. Get one in Config.";
        case "downloading":
            return "Waiting for the model to download.";
        case "failed":
            return "The model could not be loaded. Config has the others.";
        default:
            return "Waiting for the model to load.";
        }
        if (screen.summaryAsked)
            return screen.summaryRuns;
        return screen.bridge.busy ? "Waiting for the current step to finish." : "";
    }
    // What a run about to start does to summaries that are there already.
    function replaceText(): string {
        if (screen.overwrite && screen.tally.STOPPED + screen.tally.FAILED > 0)
            return "Existing summaries will be replaced, except those this batch has written.";
        switch (screen.tally.replacing) {
        case 0:
            return "";
        case 1:
            return "1 existing summary will be replaced.";
        default:
            return screen.tally.replacing + " existing summaries will be replaced.";
        }
    }
    function statusText(): string {
        switch (screen.bridge.batchState) {
        case "running":
            return "The folder and the options are locked while the batch runs.";
        case "stopping":
            return "Stopping. The summaries already written stay.";
        default:
            return screen.reason === "" ? screen.replaceText() : screen.reason;
        }
    }
    // How many rows have ``status``, in ``words``; nothing when none has.
    function count(status: string, words: string): string {
        return screen.tally[status] > 0 ? screen.tally[status] + " " + words : "";
    }
    // What the rows come to; a run takes on again what failed or was stopped.
    function countsText(): string {
        if (screen.rows.length === 0)
            return "";
        const unfinished = [screen.count("FAILED", "failed"), screen.count("STOPPED", "stopped")].filter(words => words !== "");
        const skipped = screen.tally.SKIPPED + " skipped";
        const done = screen.count("DONE", "done");
        if (!screen.idle)
            return [screen.tally.QUEUED + " to run", skipped, done, ...unfinished].filter(words => words !== "").join(" · ");
        const again = unfinished.length > 0 ? " (" + unfinished.join(", ") + ")" : "";
        return [screen.openCount + " to run" + again, skipped, done].filter(words => words !== "").join(" · ");
    }

    // What a row says under its file's name.
    function rowLine(entry: var): string {
        switch (entry.status) {
        case "PROCESSING":
            return entry.step === "" ? "" : "Step " + entry.step;
        case "DONE":
            return entry.seconds.toFixed(1) + " s" + (entry.reason === "" ? "" : " · " + entry.reason);
        case "STOPPED":
            return "Stopped before it was finished";
        default:
            return entry.reason;
        }
    }

    Connections {
        target: screen.bridge
        function onBatchRowsChanged() {
            screen.showRows();
        }
        function onBatchProgress(done, total, name) {
            screen.totalCount = total;
            screen.doneCount = done;  // files completed before the in-flight one
            screen.progress = total > 0 ? done / total : 0;
        }
        function onBatchComplete(result) {
            screen.lastResult = result;
            // Of the files this run took on: a stopped run is not a full bar.
            screen.totalCount = result.total - result.skipped;
            screen.doneCount = screen.totalCount - result.stopped - result.notRun;
            screen.progress = screen.totalCount > 0 ? screen.doneCount / screen.totalCount : 1;
            // The button may come on again once the bridge has let go of the model.
            Qt.callLater(screen.passFocusOn);
        }
    }

    // Let the bridge convert URLs (cross-platform) rather than hand-rolling it.
    FolderDialog {
        id: folderDialog
        title: "Choose a folder of documents"
        onAccepted: screen.chooseFolder(screen.bridge.urlToPath(selectedFolder.toString()))
    }
    FolderDialog {
        id: outputDialog
        title: "Choose the output folder"
        onAccepted: screen.chooseOutput(screen.bridge.urlToPath(selectedFolder.toString()))
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 24
        spacing: 12

        // -- Header -------------------------------------------------------- //
        RowLayout {
            Layout.fillWidth: true
            spacing: 16
            // A path of any length gives way to the buttons beside it.
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 5
                SectionLabel {
                    text: "BATCH QUEUE"
                }
                Text {
                    objectName: "batchFolder"
                    Layout.fillWidth: true
                    text: screen.folder !== "" ? screen.folder : "Choose a folder…"
                    textFormat: Text.PlainText
                    elide: Text.ElideMiddle
                    Accessible.role: Accessible.StaticText
                    Accessible.name: text
                    color: Theme.ink
                    font.family: Theme.serif
                    font.pixelSize: 30
                    font.weight: Font.DemiBold
                }
                Text {
                    objectName: "batchOutput"
                    Layout.fillWidth: true
                    elide: Text.ElideMiddle
                    Accessible.role: Accessible.StaticText
                    Accessible.name: text
                    text: "OUTPUT → " + (screen.outDir !== "" ? screen.outDir : "—")
                    textFormat: Text.PlainText
                    color: Theme.faint
                    font.family: Theme.mono
                    font.pixelSize: 11
                }
            }
            ConsoleButton {
                objectName: "batchFolderButton"
                text: "Choose Folder…"
                enabled: screen.idle
                onClicked: folderDialog.open()
            }
            ConsoleButton {
                objectName: "batchOutputButton"
                text: "Output…"
                enabled: screen.idle && screen.folder !== ""
                onClicked: outputDialog.open()
            }
            ConsoleButton {
                id: processButton
                objectName: "batchProcessButton"
                text: screen.idle ? "Process All" : screen.bridge.batchState === "running" ? "Stop" : "Stopping…"
                primary: screen.idle
                enabled: screen.idle ? screen.reason === "" : screen.bridge.batchState === "running"
                Accessible.description: screen.statusText()
                onClicked: screen.startOrStop()
                // Sent in place of a double click's second click, which means no
                // Stop when the first one has started the run.
                onDoubleClicked: {
                    if (screen.idle || !screen.startedByClick)
                        screen.startOrStop();
                }
            }
        }

        // -- Options ------------------------------------------------------- //
        Flow {
            Layout.fillWidth: true
            spacing: 16
            // A run keeps the options it was started with, so none moves under it.
            enabled: screen.idle
            opacity: enabled ? 1 : 0.5
            SegmentedControl {
                objectName: "batchTypeControl"
                Accessible.name: "Summary type"
                options: screen.bridge.summaryTypes
                current: screen.batchType
                onSelected: value => screen.batchType = value
            }
            SegmentedControl {
                objectName: "batchFormatControl"
                Accessible.name: "File format"
                segmentWidth: 60
                options: screen.bridge.exportFormats.map(format => format.ext)
                labels: options.map(ext => ext.toUpperCase())
                current: screen.batchFormat
                onSelected: value => screen.batchFormat = value
            }
            ConsoleToggle {
                id: recursiveToggle
                objectName: "batchRecursiveToggle"
                text: "Subfolders"
            }
            ConsoleToggle {
                id: overwriteToggle
                objectName: "batchOverwriteToggle"
                text: "Replace existing"
            }
        }

        // -- Why not, what next --------------------------------------------- //
        RowLayout {
            Layout.fillWidth: true
            // As high as its buttons, so that nothing jumps as one comes or goes.
            Layout.minimumHeight: 34
            spacing: 12
            Text {
                objectName: "batchReasonLine"
                Layout.fillWidth: true
                text: screen.statusText()
                textFormat: Text.PlainText
                Accessible.role: Accessible.StaticText
                Accessible.name: text
                color: screen.idle && screen.reason === "" ? Theme.statusWarn : Theme.text
                font.family: Theme.body
                font.pixelSize: 13
                wrapMode: Text.Wrap
                // Room for a path of any usual length and what is wrong with it.
                maximumLineCount: 5
                elide: Text.ElideRight
            }
            ConsoleButton {
                objectName: "batchStopSummary"
                visible: screen.idle && screen.reason === screen.summaryRuns
                text: screen.bridge.summaryState === "stopping" ? "Stopping…" : "Stop the Summary"
                enabled: screen.bridge.summaryState !== "stopping"
                onClicked: screen.bridge.cancelSummarize()
            }
            ConsoleButton {
                id: openOutputButton
                objectName: "batchOpenOutputButton"
                visible: screen.lastResult.outUrl !== undefined
                text: "Open Output Folder"
                onClicked: {
                    if (!Qt.openUrlExternally(screen.lastResult.outUrl))
                        screen.bridge.toast("The output folder could not be opened: " + screen.lastResult.outFolder);
                }
            }
        }

        // -- Overall strip ------------------------------------------------- //
        RowLayout {
            Layout.fillWidth: true
            spacing: 12
            Text {
                text: "OVERALL"
                color: Theme.faint
                font.family: Theme.mono
                font.pixelSize: 10
                font.letterSpacing: 1.3
            }
            ProgressBar {
                id: bar
                objectName: "batchBar"
                Layout.fillWidth: true
                Layout.preferredHeight: 3
                Accessible.name: "Overall progress"
                value: screen.progress
                background: Rectangle {
                    radius: 1.5
                    color: Theme.block
                }
                contentItem: Item {
                    Rectangle {
                        width: parent.width * bar.position
                        height: parent.height
                        radius: 1.5
                        gradient: Gradient {
                            orientation: Gradient.Horizontal
                            GradientStop {
                                position: 0
                                color: Theme.accentDeep
                            }
                            GradientStop {
                                position: 1
                                color: Theme.accent2
                            }
                        }
                        Behavior on width {
                            NumberAnimation {
                                duration: 500
                            }
                        }
                    }
                }
            }
            Text {
                objectName: "batchCounts"
                Accessible.role: Accessible.StaticText
                Accessible.name: text
                text: screen.countsText()
                color: Theme.faint
                font.family: Theme.mono
                font.pixelSize: 11
            }
            Text {
                objectName: "batchDone"
                Accessible.role: Accessible.StaticText
                Accessible.name: text
                visible: screen.totalCount > 0
                text: screen.doneCount + " / " + screen.totalCount
                color: Theme.accent
                font.family: Theme.mono
                font.pixelSize: 11
            }
            Text {
                objectName: "batchPercent"
                Accessible.role: Accessible.StaticText
                Accessible.name: text
                text: Math.round(screen.progress * 100) + "%"
                color: Theme.accent
                font.family: Theme.mono
                font.pixelSize: 10
            }
        }

        // -- Rows ---------------------------------------------------------- //
        ScrollList {
            id: list
            objectName: "batchList"
            Accessible.name: "Files"
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 8
            // The count alone: with the rows as the model, each step of a running
            // file would build the list anew and throw it back to its top.
            model: screen.rows.length
            delegate: Rectangle {
                id: row
                objectName: "batchRow"
                required property int index
                readonly property var entry: screen.rows[row.index] ?? {
                    name: "",
                    status: "QUEUED",
                    reason: "",
                    refused: false,
                    detail: "",
                    seconds: 0,
                    step: ""
                }
                readonly property string line: screen.rowLine(row.entry)
                // The error's own message, which can quote the document, comes last.
                readonly property string full: [row.line, row.entry.status === "FAILED" ? row.entry.detail : ""].filter(words => words !== "").join("\n")
                width: ListView.view ? ListView.view.width : 0
                height: Math.max(64, title.height + (row.line === "" ? 0 : 3 + note.height) + 20)
                Accessible.role: Accessible.ListItem
                Accessible.name: row.entry.name + ", " + row.entry.status.toLowerCase()
                Accessible.description: row.full
                radius: 3
                color: Theme.kpRest
                border.width: 1
                border.color: Theme.line
                HoverHandler {
                    id: hover
                }
                ToolTip {
                    id: tip
                    objectName: "batchRowDetail"
                    text: [title.truncated ? title.text : "", row.full].filter(words => words !== "").join("\n")
                    visible: hover.hovered && tip.text !== ""
                    delay: 400
                    width: Math.min(tip.implicitWidth, row.width)
                    contentItem: Text {
                        text: tip.text
                        // A message can hold anything, an image's address included.
                        textFormat: Text.PlainText
                        color: Theme.ink
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.Wrap
                        maximumLineCount: 10
                        elide: Text.ElideRight
                    }
                    background: Rectangle {
                        radius: 3
                        color: Theme.shellTop
                        border.width: 1
                        border.color: Theme.line2
                    }
                }
                Hex {
                    id: number
                    anchors.left: parent.left
                    anchors.leftMargin: 16
                    anchors.verticalCenter: parent.verticalCenter
                    size: 22
                    glyph: String(row.index + 1).padStart(2, "0")
                    glyphSize: 9
                }
                Column {
                    anchors.left: number.right
                    anchors.leftMargin: 14
                    anchors.right: chip.left
                    anchors.rightMargin: 14
                    y: Math.round((row.height - height) / 2)
                    spacing: 3
                    Text {
                        id: title
                        objectName: "batchRowName"
                        width: parent.width
                        height: Math.ceil(implicitHeight)
                        text: row.entry.name
                        textFormat: Text.PlainText
                        color: Theme.inkSoft
                        font.family: Theme.body
                        font.pixelSize: 13
                        // A path with subfolders has the file's name at its end.
                        elide: Text.ElideMiddle
                    }
                    Text {
                        id: note
                        objectName: "batchRowReason"
                        width: parent.width
                        height: Math.ceil(implicitHeight)
                        visible: text !== ""
                        text: row.line
                        textFormat: Text.PlainText
                        color: Theme.text
                        font.family: Theme.body
                        font.pixelSize: 12
                        wrapMode: Text.Wrap
                        maximumLineCount: 2
                        elide: Text.ElideRight
                    }
                }
                StatusChip {
                    id: chip
                    anchors.right: parent.right
                    anchors.rightMargin: 16
                    anchors.verticalCenter: parent.verticalCenter
                    status: row.entry.status
                    meta: row.entry.status === "PROCESSING" ? row.entry.step : ""
                }
            }

            // Empty hint before the first folder.
            Text {
                anchors.centerIn: parent
                visible: screen.folder === "" && list.count === 0
                text: "Choose a folder of documents to begin"
                color: Theme.faint
                font.family: Theme.mono
                font.pixelSize: 13
                font.letterSpacing: 1
            }
        }
    }
}
