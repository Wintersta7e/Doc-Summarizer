pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls.Basic
import App

// The Summary screen's model strip: until a model is ready, what the model's
// file is doing, its progress, and the first-run panel's actions less its
// dismissals — the file's address, size and SHA-256 for a manual fetch
// included. Past `maxHeight` it scrolls, so the screen below keeps its room.
Rectangle {
    id: strip
    objectName: "modelStrip"

    // The ConsoleBridge, passed down from the host.
    required property var bridge
    // The tallest the strip grows before it scrolls.
    property real maxHeight: 220

    readonly property var info: strip.bridge.downloadInfo
    readonly property string phase: strip.info.state
    readonly property bool transferring: strip.phase === "downloading" || strip.phase === "importing"
    readonly property real fraction: strip.info.bytesTotal > 0 ? Math.min(1, strip.info.bytesDone / strip.info.bytesTotal) : 0

    function gb(bytes: real): string {
        return (bytes / 1e9).toFixed(1);
    }

    function stateLine(): string {
        const info = strip.info;
        const counts = strip.gb(info.bytesDone) + " of " + strip.gb(info.bytesTotal) + " GB";
        switch (strip.phase) {
        case "missing":
            return "No model yet · " + info.name + " · " + strip.gb(info.bytesTotal) + " GB";
        case "partial":
            return "Partly downloaded · " + info.name + " · " + counts;
        case "downloading":
            return "Downloading " + info.name + " · " + counts + (info.rate > 0 ? " · " + (info.rate / 1e6).toFixed(1) + " MB/s" : "");
        case "importing":
            return "Copying the model file · " + counts;
        case "verifying":
            return "Checking the model file…";
        case "damaged":
            return info.name + " does not match the published model";
        case "failed":
            return info.name + " is not ready";
        default:
            return strip.bridge.modelState === "failed" ? info.name + " could not be loaded" : "Loading " + info.name + "…";
        }
    }

    implicitHeight: Math.min(body.implicitHeight + 24, strip.maxHeight)
    radius: 4
    color: Theme.block
    border.width: 1
    border.color: Theme.line

    Flickable {
        id: scroller
        anchors.fill: parent
        anchors.margins: 12
        clip: true
        contentWidth: width
        contentHeight: body.implicitHeight
        boundsBehavior: Flickable.StopAtBounds

        ColumnLayout {
            id: body
            width: scroller.width
            spacing: 8

            Text {
                objectName: "modelStripState"
                Layout.fillWidth: true
                text: strip.stateLine()
                textFormat: Text.PlainText
                color: strip.phase === "damaged" || strip.phase === "failed" ? Theme.statusError : Theme.label
                font.family: Theme.mono
                font.pixelSize: 11
                font.letterSpacing: 0.6
                wrapMode: Text.WordWrap
            }

            ProgressBar {
                Layout.fillWidth: true
                visible: strip.transferring || strip.phase === "verifying"
                indeterminate: strip.phase === "verifying"
                from: 0
                to: 1
                value: strip.fraction
            }

            Text {
                objectName: "modelStripError"
                Layout.fillWidth: true
                visible: strip.phase === "failed" && strip.info.error !== ""
                text: strip.info.error
                textFormat: Text.PlainText
                color: Theme.statusError
                font.family: Theme.body
                font.pixelSize: 13
                wrapMode: Text.WordWrap
            }

            AcquisitionActions {
                Layout.fillWidth: true
                bridge: strip.bridge
                inPanel: false
            }
        }
    }
}
