import QtQuick
import App

// Batch status pill: DONE (accent) / PROCESSING (brass, pulsing) / QUEUED (dim) /
// FAILED (error) / SKIPPED (label) / STOPPED (warn, still). The status is always
// spelled out; `meta` after it is the step a running file is at.
Rectangle {
    id: chip
    property string status: "QUEUED"
    property string meta: ""

    readonly property color hue: status === "DONE" ? Theme.accent : status === "PROCESSING" ? Theme.brass : status === "FAILED" ? Theme.statusError : status === "SKIPPED" ? Theme.label : status === "STOPPED" ? Theme.statusWarn : Theme.dim

    // From the words themselves: the row round them is measured a frame later.
    implicitWidth: Math.ceil(label.implicitWidth + (meta === "" ? 0 : 8 + step.implicitWidth)) + 22
    implicitHeight: 22
    radius: 2
    color: "transparent"
    border.width: 1
    border.color: Qt.rgba(hue.r, hue.g, hue.b, 0.35)

    Row {
        anchors.centerIn: parent
        spacing: 8
        Text {
            id: label
            anchors.verticalCenter: parent.verticalCenter
            text: chip.status === "PROCESSING" ? "SUMMARIZING…" : chip.status
            color: chip.hue
            font.family: Theme.mono
            font.pixelSize: 9
            font.letterSpacing: 1
            SequentialAnimation on opacity {
                running: chip.status === "PROCESSING"
                loops: Animation.Infinite
                NumberAnimation {
                    to: 0.4
                    duration: 700
                }
                NumberAnimation {
                    to: 1.0
                    duration: 700
                }
            }
        }
        Text {
            id: step
            anchors.verticalCenter: parent.verticalCenter
            visible: chip.meta !== ""
            text: chip.meta
            color: Theme.dim
            font.family: Theme.mono
            font.pixelSize: 9
        }
    }
}
