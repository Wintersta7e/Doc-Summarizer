pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import App

// One model in Config's list: what its file is, what it needs against this
// machine, why it cannot be used, and the actions it allows. Names, licences
// and errors come from files, so they are shown as plain text.
RowLayout {
    id: row
    objectName: "modelRow"

    // The ConsoleBridge, passed down from the host.
    required property var bridge
    // One entry of the bridge's model list.
    required property var modelData
    // Whether a download, a copy or a check runs, on whichever model.
    required property bool jobRunning
    property string rowKey: row.modelData.key
    readonly property bool local: row.modelData.source === "local"
    readonly property bool damaged: row.modelData.status === "damaged"
    // A file from elsewhere that is no model the app can load; `reasonText` says why.
    readonly property bool unusable: row.local && row.modelData.reason !== ""
    // The action that has the keyboard, if one of this row's does.
    readonly property Item focusedAction: row.actions().find(action => action.activeFocus) ?? null

    // Remove was clicked; the host asks before anything is deleted.
    signal removeAsked

    // The row's actions, in Tab order.
    function actions(): list<Item> {
        return [selectAction, downloadAction, removeAction];
    }

    // The first action a key press would reach; null when the row offers none.
    function firstAction(): Item {
        return row.actions().find(action => action.visible && action.enabled) ?? null;
    }

    function size(bytes: real): string {
        return bytes < 5e7 ? (bytes / 1e6).toFixed(1) + " MB" : (bytes / 1e9).toFixed(1) + " GB";
    }

    function amount(gigabytes: real, detected: bool): string {
        return detected ? Number(gigabytes.toFixed(1)) + " GB" : "not detected";
    }

    // A local file was never matched against a published model, so it is never VERIFIED.
    function statusText(): string {
        if (row.unusable)
            return "CANNOT BE USED";
        if (row.local)
            return "IMPORTED · not tested by DocSummarizer";
        switch (row.modelData.status) {
        case "verified":
            return "VERIFIED";
        case "partial":
            return "PARTIAL";
        case "damaged":
            return "DAMAGED";
        case "missing":
            return "NOT DOWNLOADED";
        default:
            return "NOT YET CHECKED";
        }
    }

    function statusColor(): color {
        if (row.unusable)
            return Theme.statusError;
        if (row.local || row.modelData.status === "verified")
            return Theme.accent;
        return row.damaged ? Theme.statusError : Theme.brass;
    }

    function requirement(): string {
        const model = row.modelData;
        if (row.unusable)
            return "";
        if (row.local)
            return "Memory requirement not rated";
        const ram = "Needs " + row.amount(model.minRamGb, true) + " RAM · this PC: " + row.amount(model.ramTotalGb, model.ramTotalGb >= 0);
        if (model.minVramGb < 0)
            return ram;
        return ram + " · " + row.amount(model.minVramGb, true) + " graphics memory · this PC: " + row.amount(model.vramTotalGb, model.vramTotalGb >= 0);
    }

    // A text a screen reader reads out as it stands, cut short on screen or not.
    component Readout: Text {
        Accessible.role: Accessible.StaticText
        Accessible.name: text
    }

    spacing: 16

    ColumnLayout {
        Layout.fillWidth: true
        spacing: 4
        Readout {
            objectName: "modelRowName"
            Layout.fillWidth: true
            text: row.modelData.name
            textFormat: Text.PlainText
            color: Theme.ink
            font.family: Theme.body
            font.pixelSize: 14
            wrapMode: Text.WrapAtWordBoundaryOrAnywhere
        }
        RowLayout {
            Layout.fillWidth: true
            spacing: 14
            Readout {
                objectName: "modelRowStatus"
                text: row.statusText()
                color: row.statusColor()
                font.family: Theme.mono
                font.pixelSize: 10
                font.letterSpacing: 1
            }
            Readout {
                objectName: "modelRowActive"
                visible: row.modelData.active || row.modelData.inUse
                text: !row.modelData.inUse ? "NOT LOADED" : row.modelData.active ? "IN USE" : "LOADING…"
                color: row.modelData.inUse ? Theme.accent : Theme.brass
                font.family: Theme.mono
                font.pixelSize: 10
                font.letterSpacing: 1
            }
            Readout {
                objectName: "modelRowRecommended"
                visible: row.modelData.recommended
                text: "RECOMMENDED"
                color: Theme.brass
                font.family: Theme.mono
                font.pixelSize: 10
                font.letterSpacing: 1
            }
            Item {
                Layout.fillWidth: true
            }
        }
        Readout {
            objectName: "modelRowFacts"
            Layout.fillWidth: true
            text: [row.modelData.quant, row.size(row.modelData.sizeBytes), row.modelData.license].filter(fact => fact !== "").join(" · ").replace(/\s+/g, " ")
            textFormat: Text.PlainText
            color: Theme.text
            font.family: Theme.mono
            font.pixelSize: 11
            font.letterSpacing: 0.6
            elide: Text.ElideRight
        }
        Readout {
            objectName: "modelRowRequirement"
            Layout.fillWidth: true
            visible: text !== ""
            text: row.requirement()
            color: Theme.faint
            font.family: Theme.body
            font.pixelSize: 12
            wrapMode: Text.WordWrap
        }
        Readout {
            objectName: "modelRowReason"
            Layout.fillWidth: true
            visible: text !== ""
            text: row.modelData.reasonText
            textFormat: Text.PlainText
            color: Theme.statusError
            font.family: Theme.body
            font.pixelSize: 12
            wrapMode: Text.WrapAtWordBoundaryOrAnywhere
        }
        Readout {
            objectName: "modelRowLastError"
            Layout.fillWidth: true
            visible: text !== ""
            text: row.modelData.lastError
            textFormat: Text.PlainText
            color: Theme.statusError
            font.family: Theme.body
            font.pixelSize: 12
            wrapMode: Text.WrapAtWordBoundaryOrAnywhere
        }
        Readout {
            objectName: "modelRowDownloadNote"
            Layout.fillWidth: true
            visible: downloadAction.visible
            // What the click fetches, said before any byte moves.
            text: (row.modelData.status === "partial" ? "Downloads the rest of " : "Downloads ") + row.size(row.modelData.sizeBytes) + (row.bridge.downloadInfo.host !== "" ? " from " + row.bridge.downloadInfo.host : "")
            textFormat: Text.PlainText
            color: Theme.faint
            font.family: Theme.body
            font.pixelSize: 12
            wrapMode: Text.WordWrap
        }
    }
    ConsoleButton {
        id: selectAction
        objectName: "modelRowSelect"
        visible: row.modelData.present && row.modelData.compatible && !row.modelData.inUse && !row.damaged
        text: "Select"
        Accessible.name: "Select " + row.modelData.name
        onClicked: row.bridge.selectModel(row.rowKey)
    }
    ConsoleButton {
        id: downloadAction
        objectName: "modelRowDownload"
        // The active model's damage is repaired from the card above. Without an
        // engine nothing could run what a click fetches.
        visible: !row.bridge.engineMissing && !row.local && !row.modelData.retired && (!row.modelData.present || (row.damaged && !row.modelData.active))
        enabled: !row.jobRunning
        text: row.damaged ? "Repair" : row.modelData.status === "partial" ? "Resume" : "Download"
        Accessible.name: text + " " + row.modelData.name
        onClicked: row.bridge.beginDownload(row.rowKey)
    }
    ConsoleButton {
        id: removeAction
        objectName: "modelRowRemove"
        // A model in use, or the one a running job writes, stays.
        visible: row.modelData.present && !row.modelData.active && !row.modelData.inUse && !(row.jobRunning && row.bridge.downloadInfo.modelId === row.rowKey)
        text: "Remove"
        Accessible.name: "Remove " + row.modelData.name
        onClicked: row.removeAsked()
    }
}
