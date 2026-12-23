pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Controls.Basic
import QtQuick.Dialogs
import QtQuick.Layouts
import App

// The actions a model's download state offers, one button each, shared by the
// first-run panel and the model strip. `order` is the table: which actions a
// state shows, primary first. A failed download always offers Retry, a model
// file already on disk and (in the panel) Not now, and names the exact file —
// address, size, SHA-256 — so it can be fetched another way and used here.
// Where retrying cannot help (no verified connection, no route to the server,
// downloads turned off) the model file is the primary action.
GridLayout {
    id: root

    // The ConsoleBridge, passed down from the host.
    required property var bridge
    // The download map the actions describe; the bridge's own by default.
    property var info: root.bridge.downloadInfo
    // Inside the first-run panel: Not now and Continue dismiss it.
    property bool inPanel: false
    // Hold Download while the hardware check may still change the model.
    property bool holdDownload: false

    readonly property string phase: root.info.state
    readonly property bool fileFirst: root.phase === "failed" && ["tls", "unreachable", "offline"].indexOf(root.info.errorKind) !== -1
    readonly property bool retrying: typeof root.info.retryInSeconds === "number" && root.info.retryInSeconds > 0
    // The wait before attempt 2 may be an unreachable host's only retry, so
    // the total is named only from attempt 3, which only a dropped transfer reaches.
    readonly property string attemptTotal: root.info.attempt > 2 ? " of " + root.bridge.downloadAttempts : ""
    // The items shown in this state, top to bottom; none that fetches a model
    // which nothing here could run.
    readonly property var order: root.bridge.engineMissing ? root.stateOrder.filter(name => !["acqDownload", "acqResume", "acqRetry", "manualRoute"].includes(name)) : root.stateOrder
    readonly property var stateOrder: {
        const dismiss = root.inPanel ? ["acqNotNow"] : [];
        const manual = root.info.url !== "" ? ["manualRoute"] : [];
        switch (root.phase) {
        case "missing":
            return ["acqDownload", "acqUseFile"].concat(dismiss);
        case "partial":
            return ["acqResume", "acqDeletePartial", "acqUseFile"].concat(dismiss);
        case "downloading":
        case "importing":
            return ["acqCancel"].concat(root.inPanel ? ["acqContinue"] : [], root.retrying ? ["acqRetrying"] : []);
        case "failed":
            if (root.fileFirst)
                return ["acqUseFile"].concat(manual, ["acqRetry"], dismiss);
            return ["acqRetry", "acqUseFile"].concat(manual, dismiss);
        default:
            return [];
        }
    }

    function offers(name: string): bool {
        return root.order.indexOf(name) !== -1;
    }

    function rowOf(name: string): int {
        return Math.max(0, root.order.indexOf(name));
    }

    function gb(bytes: real): string {
        return (bytes / 1e9).toFixed(1);
    }

    // Give focus to the primary action, else the first one that takes a click.
    function focusFirst() {
        const live = [download, resume, cancel, useFile, retry, deletePartial, notNow, continueButton].filter(button => root.offers(button.objectName) && button.enabled);
        const pick = live.find(button => button.primary) || live[0];
        if (pick)
            pick.forceActiveFocus(Qt.TabFocusReason);
    }

    columns: 1
    rowSpacing: 8

    ConsoleButton {
        id: download
        objectName: "acqDownload"
        Layout.row: root.rowOf(download.objectName)
        Layout.fillWidth: true
        visible: root.offers(download.objectName)
        primary: true
        enabled: root.info.allowed && !root.holdDownload
        text: root.holdDownload ? "Checking this computer…" : "Download"
        onClicked: root.bridge.beginDownload(root.info.modelId)
    }

    ConsoleButton {
        id: resume
        objectName: "acqResume"
        Layout.row: root.rowOf(resume.objectName)
        Layout.fillWidth: true
        visible: root.offers(resume.objectName)
        primary: true
        enabled: root.info.allowed
        text: "Resume · " + root.gb(root.info.bytesDone) + " of " + root.gb(root.info.bytesTotal) + " GB"
        onClicked: root.bridge.beginDownload(root.info.modelId)
    }

    ConsoleButton {
        id: cancel
        objectName: "acqCancel"
        Layout.row: root.rowOf(cancel.objectName)
        Layout.fillWidth: true
        visible: root.offers(cancel.objectName)
        text: "Cancel"
        onClicked: root.bridge.cancelDownload()
    }

    ConsoleButton {
        id: deletePartial
        objectName: "acqDeletePartial"
        Layout.row: root.rowOf(deletePartial.objectName)
        Layout.fillWidth: true
        visible: root.offers(deletePartial.objectName)
        text: "Delete partial download"
        onClicked: root.bridge.discardPartialDownload()
    }

    ConsoleButton {
        id: continueButton
        objectName: "acqContinue"
        Layout.row: root.rowOf(continueButton.objectName)
        Layout.fillWidth: true
        visible: root.offers(continueButton.objectName)
        text: root.phase === "importing" ? "Continue while it copies" : "Continue while it downloads"
        onClicked: root.bridge.dismissFirstRun()
    }

    ConsoleButton {
        id: useFile
        objectName: "acqUseFile"
        Layout.row: root.rowOf(useFile.objectName)
        Layout.fillWidth: true
        visible: root.offers(useFile.objectName)
        primary: root.fileFirst
        text: "Use a model file I already have…"
        onClicked: modelDialog.open()
    }

    // The manual route: everything needed to fetch the file elsewhere.
    ColumnLayout {
        objectName: "manualRoute"
        Layout.row: root.rowOf("manualRoute")
        Layout.fillWidth: true
        visible: root.offers("manualRoute")
        spacing: 4

        Text {
            Layout.fillWidth: true
            text: "To fetch it another way, download this address, check the size and SHA-256, then use the file:"
            color: Theme.faint
            font.family: Theme.body
            font.pixelSize: 12
            wrapMode: Text.WordWrap
        }
        CopyField {
            objectName: "acqUrl"
            text: root.info.url
            Accessible.name: "Download address"
        }
        CopyField {
            objectName: "acqSize"
            text: Math.round(root.info.bytesTotal) + " bytes (" + root.gb(root.info.bytesTotal) + " GB)"
            Accessible.name: "File size"
        }
        CopyField {
            objectName: "acqSha256"
            text: root.info.sha256
            Accessible.name: "SHA-256"
        }
    }

    ConsoleButton {
        id: retry
        objectName: "acqRetry"
        Layout.row: root.rowOf(retry.objectName)
        Layout.fillWidth: true
        visible: root.offers(retry.objectName)
        primary: !root.fileFirst
        enabled: root.info.allowed
        text: "Retry"
        onClicked: root.bridge.beginDownload(root.info.modelId)
    }

    Text {
        objectName: "acqRetrying"
        Layout.row: root.rowOf("acqRetrying")
        Layout.fillWidth: true
        visible: root.offers("acqRetrying")
        text: root.retrying ? "Retrying in " + Math.ceil(root.info.retryInSeconds) + " s (attempt " + root.info.attempt + root.attemptTotal + ")" : ""
        color: Theme.brass
        font.family: Theme.mono
        font.pixelSize: 11
    }

    ConsoleButton {
        id: notNow
        objectName: "acqNotNow"
        Layout.row: root.rowOf(notNow.objectName)
        Layout.fillWidth: true
        visible: root.offers(notNow.objectName)
        text: "Not now"
        onClicked: root.bridge.dismissFirstRun()
    }

    FileDialog {
        id: modelDialog
        title: "Choose a model file"
        nameFilters: ["GGUF model (*.gguf)"]
        onAccepted: root.bridge.importModelFile(selectedFile.toString())
    }

    // A read-only, selectable line of text that takes Tab focus.
    component CopyField: TextField {
        id: field
        Layout.fillWidth: true
        readOnly: true
        selectByMouse: true
        color: Theme.text
        font.family: Theme.mono
        font.pixelSize: 11
        background: Rectangle {
            implicitHeight: 28
            radius: 2
            color: Theme.block
            border.width: 1
            border.color: Theme.line2

            FocusRing {
                visible: field.activeFocus
            }
        }
    }
}
