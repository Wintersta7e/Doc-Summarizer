pragma ComponentBehavior: Bound
import QtQuick
import QtQuick.Layouts
import App

// Persistent top bar: hex logo + identity + network badge + the model, where it
// runs and its state + theme toggle. Everything it says comes from the bridge.
// Where the window is too narrow, the model's name and the card's give way; the
// version, the badge and the state are always whole.
Rectangle {
    id: bar

    // The ConsoleBridge, passed down from Main.qml.
    required property var bridge
    height: 66
    color: "transparent"

    // What the model is doing, with how far a download or the reading of its file is.
    function stateText(): string {
        const words = {
            missing: "NO MODEL",
            downloading: "DOWNLOADING",
            loading: "LOADING",
            preparing: "PREPARING",
            ready: "READY",
            failed: "LOAD FAILED"
        };
        const state = bar.bridge.modelState;
        const info = bar.bridge.downloadInfo;
        // A file read to its end still has to be loaded, and one at 0 may be waiting.
        const reading = state === "loading" && ["importing", "verifying"].includes(info.state) && info.bytesDone > 0 && info.bytesDone < info.bytesTotal;
        const counted = reading || (state === "downloading" && info.bytesTotal > 0);
        return words[state] + (counted ? " " + Math.round(100 * Math.min(1, info.bytesDone / info.bytesTotal)) + "%" : "");
    }

    component Separator: Text {
        text: "   |   "
        color: Theme.dim
        font.family: Theme.mono
        font.pixelSize: 10
    }

    // A readout's text; a screen reader hears it whole where it is cut short on screen.
    component Readout: Text {
        Accessible.role: Accessible.StaticText
        Accessible.name: text
        textFormat: Text.PlainText
        color: Theme.accent
        font.family: Theme.mono
        font.pixelSize: 10
        font.letterSpacing: 1
    }

    RowLayout {
        anchors.fill: parent
        anchors.leftMargin: 22
        anchors.rightMargin: 22
        spacing: 16

        // Hex logo mark (outer hex + accent inner hex).
        Item {
            Layout.preferredWidth: 30
            Layout.preferredHeight: 30
            Hex {
                anchors.fill: parent
                fill: Theme.hexBg
                stroke: Theme.ring
            }
            Hex {
                anchors.centerIn: parent
                size: 9
                fill: Theme.accent
                stroke: "transparent"
            }
        }

        ColumnLayout {
            spacing: 0
            Text {
                text: "DocSummarizer"
                color: Theme.ink
                font.family: Theme.serif
                font.pixelSize: 17
                font.weight: Font.DemiBold
            }
            Text {
                text: "ABSTRACT CONSOLE · v" + bar.bridge.appVersion
                color: Theme.faint
                font.family: Theme.mono
                font.pixelSize: 9
                font.letterSpacing: 2
            }
        }

        Rectangle {
            Layout.preferredWidth: badge.implicitWidth + 28
            Layout.preferredHeight: 26
            radius: 2
            color: Qt.rgba(0.78, 0.66, 0.42, 0.05)
            border.width: 1
            border.color: Theme.brassRing
            Row {
                id: badge
                anchors.centerIn: parent
                spacing: 8
                Rectangle {
                    id: dot
                    width: 6
                    height: 6
                    radius: 3
                    anchors.verticalCenter: parent.verticalCenter
                    color: Theme.brassDot
                    // Breathing pulse; it holds still while the network is in use.
                    SequentialAnimation on opacity {
                        running: !bar.bridge.networkActive
                        loops: Animation.Infinite
                        onStopped: dot.opacity = 1
                        NumberAnimation {
                            to: 0.5
                            duration: 1600
                            easing.type: Easing.InOutSine
                        }
                        NumberAnimation {
                            to: 0.95
                            duration: 1600
                            easing.type: Easing.InOutSine
                        }
                    }
                }
                Text {
                    Accessible.role: Accessible.StaticText
                    Accessible.name: text
                    text: bar.bridge.networkActive ? "MODEL DOWNLOAD · NETWORK" : "OFFLINE · LOCAL CORE"
                    color: Theme.brass
                    font.family: Theme.ui
                    font.pixelSize: 10
                    font.weight: Font.Medium
                    font.letterSpacing: 1.5
                }
            }
        }

        // Right-side readout, per-segment coloring.
        Item {
            Layout.fillWidth: true
            Layout.fillHeight: true

            RowLayout {
                anchors.right: parent.right
                anchors.verticalCenter: parent.verticalCenter
                width: Math.min(implicitWidth, parent.width)
                spacing: 0

                Text {
                    id: modelText
                    objectName: "topBarModel"
                    Accessible.role: Accessible.StaticText
                    Accessible.name: text
                    visible: text !== ""
                    Layout.fillWidth: true
                    Layout.minimumWidth: Math.min(modelText.implicitWidth, 50)
                    // A local file names itself; a long name never pushes the bar apart.
                    Layout.preferredWidth: Math.min(Math.ceil(modelText.implicitWidth), 260)
                    elide: Text.ElideRight
                    text: bar.bridge.modelName.toUpperCase()
                    textFormat: Text.PlainText
                    color: Theme.faint
                    font.family: Theme.mono
                    font.pixelSize: 10
                    font.letterSpacing: 1
                }
                Separator {
                    visible: modelText.visible
                }
                Readout {
                    id: computeText
                    visible: text !== ""
                    Layout.fillWidth: true
                    // Room for "GPU · " and the layer count, whatever the card is called.
                    Layout.minimumWidth: Math.min(computeText.implicitWidth, 190)
                    Layout.preferredWidth: Math.ceil(computeText.implicitWidth)
                    elide: Text.ElideMiddle
                    text: bar.bridge.computeLabel
                }
                Separator {
                    visible: computeText.visible
                }
                Readout {
                    text: bar.stateText()
                }
            }
        }

        Rectangle {
            Layout.preferredWidth: 30
            Layout.preferredHeight: 30
            radius: 3
            color: "transparent"
            border.width: 1
            border.color: Theme.line2
            Text {
                anchors.centerIn: parent
                text: Theme.dark ? "☾" : "☀"
                color: Theme.label2
                font.pixelSize: 13
            }
            ClickArea {
                objectName: "themeToggle"
                anchors.fill: parent
                name: Theme.dark ? "Switch to the light theme" : "Switch to the dark theme"
                onActivated: {
                    Theme.dark = !Theme.dark;
                    bar.bridge.setAppearance(Theme.dark ? "Dark" : "Light");
                }
            }
        }
    }

    Rectangle {
        anchors.bottom: parent.bottom
        width: parent.width
        height: 1
        color: Theme.line2
    }
}
