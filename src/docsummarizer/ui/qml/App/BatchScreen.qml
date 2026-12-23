pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Layouts
import QtQuick.Dialogs
import App

// Batch queue: pick a folder + output dir, process all supported docs, and watch
// per-file status (QUEUED → PROCESSING → DONE / FAILED / STOPPED, or SKIPPED) plus
// an overall bar.
Item {
    id: screen

    // The ConsoleBridge, passed down from Main.qml.
    required property var bridge

    property string folder: ""
    property string outDir: ""
    property int doneCount: 0
    property int totalCount: 0
    property real progress: 0
    // Read once per change: each look at the bridge's list copies all of it.
    readonly property var rows: screen.bridge.batchRows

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
        function onBatchProgress(done, total, name) {
            screen.totalCount = total;
            screen.doneCount = done;  // files completed before the in-flight one
            screen.progress = total > 0 ? done / total : 0;
        }
        function onBatchComplete(result) {
            screen.doneCount = result.written;
            screen.totalCount = result.total;
            screen.progress = 1;
        }
    }

    // Let the bridge convert URLs (cross-platform) rather than hand-rolling it.
    FolderDialog {
        id: folderDialog
        onAccepted: screen.folder = screen.bridge.urlToPath(selectedFolder.toString())
    }
    FolderDialog {
        id: outputDialog
        onAccepted: screen.outDir = screen.bridge.urlToPath(selectedFolder.toString())
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 24
        spacing: 16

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
                    Layout.fillWidth: true
                    elide: Text.ElideMiddle
                    Accessible.role: Accessible.StaticText
                    Accessible.name: text
                    text: screen.bridge.batchRows.length + " DOCUMENTS · OUTPUT → " + (screen.outDir !== "" ? screen.outDir : "—") + " · " + screen.bridge.summaryType.toUpperCase()
                    textFormat: Text.PlainText
                    color: Theme.faint
                    font.family: Theme.mono
                    font.pixelSize: 9
                    font.letterSpacing: 1
                }
            }
            Text {
                text: screen.doneCount + " / " + (screen.totalCount > 0 ? screen.totalCount : screen.bridge.batchRows.length)
                color: Theme.accent
                font.family: Theme.mono
                font.pixelSize: 11
                font.letterSpacing: 1
                Layout.alignment: Qt.AlignVCenter
            }
            ConsoleButton {
                text: "Add Folder"
                onClicked: folderDialog.open()
            }
            ConsoleButton {
                text: "Output…"
                onClicked: outputDialog.open()
            }
            ConsoleButton {
                text: screen.bridge.busy ? "Processing…" : "Process All"
                primary: true
                enabled: screen.folder !== "" && screen.outDir !== "" && screen.bridge.modelState === "ready" && !screen.bridge.busy
                onClicked: screen.bridge.batchProcess(screen.folder, screen.outDir, {
                    summaryType: screen.bridge.summaryType,
                    format: "txt",
                    recursive: false,
                    overwrite: false
                })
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
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 3
                radius: 1.5
                color: Theme.block
                Rectangle {
                    width: parent.width * screen.progress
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
            Text {
                text: Math.round(screen.progress * 100) + "%"
                color: Theme.accent
                font.family: Theme.mono
                font.pixelSize: 10
            }
        }

        // -- Rows ---------------------------------------------------------- //
        ListView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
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
                    detail: "",
                    seconds: 0,
                    step: ""
                }
                readonly property string line: screen.rowLine(row.entry)
                // The error's own message, which can quote the document, comes second.
                readonly property string full: [row.line, row.entry.status === "FAILED" ? row.entry.detail : ""].filter(words => words !== "").join("\n")
                width: ListView.view ? ListView.view.width : 0
                height: Math.max(64, words.implicitHeight + 20)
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
                    text: row.full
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
                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 16
                    anchors.rightMargin: 16
                    spacing: 14
                    Hex {
                        size: 22
                        glyph: String(row.index + 1).padStart(2, "0")
                        glyphSize: 9
                    }
                    ColumnLayout {
                        id: words
                        Layout.fillWidth: true
                        spacing: 3
                        Text {
                            Layout.fillWidth: true
                            text: row.entry.name
                            textFormat: Text.PlainText
                            color: Theme.inkSoft
                            font.family: Theme.body
                            font.pixelSize: 13
                            elide: Text.ElideRight
                        }
                        Text {
                            objectName: "batchRowReason"
                            Layout.fillWidth: true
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
                        status: row.entry.status
                        meta: row.entry.status === "PROCESSING" ? row.entry.step : ""
                    }
                }
            }
        }
    }

    // Empty hint when nothing queued yet.
    Text {
        anchors.centerIn: parent
        visible: screen.bridge.batchRows.length === 0
        text: "Add a folder of documents to begin"
        color: Theme.faint
        font.family: Theme.mono
        font.pixelSize: 13
        font.letterSpacing: 1
    }
}
